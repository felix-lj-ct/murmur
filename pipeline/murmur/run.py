"""编排：process / reattribute / enroll / forget / import-voiceprints。App 调用，stdout 每行一个 JSON 进度。

process：ffmpeg 转 16 kHz → 阶段 1（音频环境：VAD、说话人、声纹向量、响度）→ 阶段 2（Qwen 环境：转写、
逐字对齐）→ 按句归属 + 命名 → 写库。stage1.json / raw.json 留在 work/<id>/，重新归属永远不用重跑 ASR。
任何异常都把状态写成 failed，不会停在 processing。"""
import argparse
import fcntl
import json
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from murmur import PIPELINE_VERSION, chunks, cloud, gain, paths, segment, store, transcript, voices
from murmur.attribute import attribute, embed_candidate_spans, span_key, unknown_spans

PROGRESS_TEXT = {"prepare": "准备音频", "speakers": "识别说话人", "transcribe": "转写", "align": "对齐",
                 "voices": "比对声音", "attribute": "整理", "upload": "上传到云端", "cloud": "云端转写",
                 "segment": "分段识别", "stitch": "正在拼接整理"}


class Emitter:
    """往 App 汇报进度。App 退出或崩溃后管道断开：不再汇报，但转写照常做完、结果照常写库。"""

    def __init__(self, write):
        self.write, self.dead = write, False

    def __call__(self, obj: dict) -> None:
        if self.dead:
            return
        try:
            self.write(json.dumps(obj, ensure_ascii=False))
        except (BrokenPipeError, OSError):
            self.dead = True


def _print_line(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


emit_json = Emitter(_print_line)
_child = None            # 正在跑的阶段子进程；收到 SIGTERM 时一起停掉（Qwen 占几 GB 内存）


def _log(line: str) -> None:
    f = paths.home() / "logs" / "pipeline.log"
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a") as out:
        out.write(f"{datetime.now().isoformat(timespec='seconds')} {line.rstrip()}\n")


def _run(cmd: list[str], out_path: Path, on_line) -> None:
    """stdout 写进 out_path；stderr 逐行记日志并交给 on_line。失败时带上最后几行 stderr 抛错。"""
    global _child
    _log("$ " + " ".join(cmd))
    tail = []
    with out_path.open("w") as out:
        p = _child = subprocess.Popen(cmd, stdout=out, stderr=subprocess.PIPE, text=True)
        try:
            for line in p.stderr:
                _log(line)
                tail = (tail + [line.strip()])[-5:]
                on_line(line.strip())
            p.wait()
        finally:
            _child = None
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[2]).name} 退出码 {p.returncode}：" + " | ".join(tail))


def convert(src: str, wav: Path) -> None:
    r = subprocess.run([paths.ffmpeg(), "-v", "error", "-nostdin", "-y", "-i", src, "-ar", "16000", "-ac", "1",
                        str(wav)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg 转换失败：" + r.stderr.strip()[-300:])


def run_stage1(wav: Path, on_progress, threshold: float) -> dict:
    cfg = paths.config()
    on_progress("speakers", None, None)
    out = wav.parent / "stage1.part.json"
    _run([cfg["audio_python"], "-I", str(paths.engines_dir() / "prep.py"), str(wav), cfg["models_dir"], str(threshold)],
         out, lambda line: None)
    return json.loads(out.read_text())


def run_stage2(wav: Path, stage1_path: Path, on_progress) -> dict:
    cfg = paths.config()

    def on_line(line):
        for tag, stage in (("[asr] ", "transcribe"), ("[align] ", "align")):
            if line.startswith(tag) and "/" in line:
                n, total = line[len(tag):].split("/", 1)
                if n.isdigit() and total.isdigit():
                    on_progress(stage, int(n), int(total))

    out = wav.parent / "raw.part.json"
    _run([cfg["qwen_python"], "-I", str(paths.engines_dir() / "transcribe.py"),
          paths.snapshot(cfg["asr_repo"]), paths.snapshot(cfg["aligner_repo"]), str(wav), str(stage1_path),
          paths.asr_prompt()],
         out, on_line)
    return json.loads(out.read_text())


def run_embed(wav: Path, spans: list, on_progress) -> list:
    """音频环境给每个时间段算声纹向量（engines/embed_spans.py）。"""
    cfg = paths.config()
    spans_file, out = wav.parent / "spans.part.json", wav.parent / "vectors.part.json"
    spans_file.write_text(json.dumps(spans))
    _run([cfg["audio_python"], "-I", str(paths.engines_dir() / "embed_spans.py"), str(wav), cfg["models_dir"],
          str(spans_file)], out, lambda line: None)
    return json.loads(out.read_text())


def _save_span_vectors(work: Path, vectors: list) -> int:
    kept = {span_key(v["start"]): v["vector"] for v in vectors if v.get("vector")}
    (work / "span_vectors.json").write_text(json.dumps(kept))
    return len(kept)


def _attribute_one(db, rec) -> int:
    work = paths.work_dir(rec["id"])
    stage1 = json.loads((work / "stage1.json").read_text())
    raw = json.loads((work / "raw.json").read_text())
    sv = work / "span_vectors.json"
    result = attribute(stage1, raw, rec["started_at"], voices.people(db), me=paths.config()["me"],
                       confirmed=voices.confirmed(db, rec["id"]), quiet_db=paths.config()["quiet_db"],
                       span_vectors=json.loads(sv.read_text()) if sv.exists() else None)
    store.replace_speakers(db, rec["id"], result["speakers"])
    store.replace_utterances(db, rec["id"], result["utterances"])
    return len(result["utterances"])


def threshold_for(db, rec_id: str) -> float:
    """这条录音选过灵敏度就用它，否则按录音设备取。"""
    row = db.execute("select value from meta where key = ?", (f"vad:{rec_id}",)).fetchone()
    if row:
        return float(row[0])
    dev = store.device(db, rec_id)
    return paths.vad_threshold(dev["id"] if dev else None)


def job_lock(rec_id: str):
    """每条录音一把锁：App 崩溃重启时上一次转写可能还在跑，新的那次等它结束，不重复转写。"""
    work = paths.work_dir(rec_id)
    work.mkdir(parents=True, exist_ok=True)
    return (work / ".lock").open("w")


def asr_chunk_for(db, rec_id: str):
    """识别前把长语音段切到多长（秒）。这条录音选过就用它，否则 config.json asr_chunk_max；都没有 = 不切。"""
    row = db.execute("select value from meta where key = ?", (f"asrchunk:{rec_id}",)).fetchone()
    if row:
        return float(row[0])
    v = paths.config().get("asr_chunk_max")
    return float(v) if v else None


def engine_for(db, rec_id: str, choice=None) -> str:
    """用哪个识别引擎：这次明确选的 > 这条录音上次用的 > config.json asr_engine > 本地。"""
    for c in (choice, store.engine_of(db, rec_id), paths.config().get("asr_engine")):
        if c in ("local", "assemblyai"):
            return c
    return "local"


def process(rec_id: str, convert=convert, run_stage1=run_stage1, run_stage2=run_stage2, emit=emit_json,
            vad: float | None = None, run_embed=run_embed, normalize=gain.normalize,
            asr_chunk: float | None = None, engine: str | None = None, run_cloud=cloud.transcribe) -> int:
    """vad：这次用的语音检测灵敏度（界面「重新转写」里选的）；记在这条录音上，以后重转沿用。
    asr_chunk：识别更细（长段切到这么多秒）；0 = 改回标准并清掉这条录音的选择；同样记在录音上。"""
    db = store.connect()
    if vad is not None:
        db.execute("insert or replace into meta values (?, ?)", (f"vad:{rec_id}", str(vad)))
        db.commit()
    if asr_chunk is not None:
        if asr_chunk > 0:
            db.execute("insert or replace into meta values (?, ?)", (f"asrchunk:{rec_id}", str(asr_chunk)))
        else:
            db.execute("delete from meta where key = ?", (f"asrchunk:{rec_id}",))
        db.commit()
    lock = job_lock(rec_id)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        emit({"stage": "waiting"})
        fcntl.flock(lock, fcntl.LOCK_EX)
        rec = store.recording(db, rec_id)
        if rec is not None and rec["status"] == "done":
            n = db.execute("select count(*) from utterances where recording_id = ?", (rec_id,)).fetchone()[0]
            emit({"stage": "done", "utterances": n})
            lock.close()
            return n
    try:
        return _process(db, rec_id, convert, run_stage1, run_stage2, emit, run_embed, normalize,
                        engine_for(db, rec_id, engine), run_cloud)
    finally:
        lock.close()


def _process(db, rec_id, convert, run_stage1, run_stage2, emit, run_embed, normalize, engine="local",
             run_cloud=cloud.transcribe) -> int:
    try:
        rec = store.recording(db, rec_id)
        if rec is None:
            raise ValueError(f"没有这条录音：{rec_id}")
        work = paths.work_dir(rec_id)
        work.mkdir(parents=True, exist_ok=True)
        wav = work / "a.wav"

        def progress(stage, n=None, total=None):
            line = {"stage": stage, **({"n": n, "total": total} if total else {})}
            emit(line)
            text = PROGRESS_TEXT.get(stage, stage) + (f" {n}/{total}" if total else "")
            store.set_status(db, rec_id, "processing", progress=text)

        progress("prepare")
        convert(rec["audio_path"], wav)
        try:                           # 音量太小就先放大；失败不影响转写
            store.set_gain(db, rec_id, normalize(wav))
        except Exception as e:
            _log(f"[{rec_id}] normalize failed: {e}")
            store.set_gain(db, rec_id, 0.0)
        stage1 = run_stage1(wav, progress, threshold_for(db, rec_id))
        limit = asr_chunk_for(db, rec_id)
        if limit:                      # 识别更细：只改喂给识别的分段，原来的语音段留在 chunks_vad
            stage1 = {**stage1, "chunks_vad": stage1["chunks"],
                      "chunks": chunks.split(stage1["chunks"], stage1.get("loudness_db") or [],
                                             stage1.get("loudness_step") or 0.1, limit)}
        (work / "stage1.json").write_text(json.dumps(stage1, ensure_ascii=False))
        if engine == "assemblyai":     # 只换「语音转文字」这一步：说话人分离、声纹、小声过滤都还是本地的
            raw = run_cloud(rec["audio_path"], progress)
        else:
            raw = run_stage2(wav, work / "stage1.json", progress)
        (work / "raw.json").write_text(json.dumps(raw, ensure_ascii=False))
        spans = embed_candidate_spans(stage1, raw)
        if spans:                      # 给所有足够长的句子算声纹：用于声纹变化防合并、误标复核与未知句认人；算不出来也不影响转写
            progress("voices")
            try:
                _save_span_vectors(work, run_embed(wav, spans, progress))
            except Exception as e:
                _log(f"[{rec_id}] embed spans failed: {e}")
        progress("attribute")
        n = _attribute_one(db, rec)
        store.set_engine(db, rec_id, engine)
        store.bump_trev(db, rec_id)    # 文字整体换了：之前生成的整理稿过期
        for f in ("a.wav", "stage1.part.json", "raw.part.json"):
            (work / f).unlink(missing_ok=True)
        store.set_status(db, rec_id, "done", duration=rec["duration"] or stage1["duration"],
                         pipeline_version=PIPELINE_VERSION)
        transcript.write(db, rec_id)
        emit({"stage": "done", "utterances": n})
        return n
    except Exception as e:
        msg = str(e) or type(e).__name__
        _log(f"[{rec_id}] failed: {msg}")
        if store.recording(db, rec_id) is not None:
            store.set_status(db, rec_id, "failed", error=msg)
        emit({"error": msg})
        raise


def _process_segment_unlocked(
    db,
    rec_id: str,
    seg_index: int,
    audio_path: str,
    convert=convert,
    run_stage1=run_stage1,
    run_stage2=run_stage2,
    emit=emit_json,
    run_embed=run_embed,
    normalize=gain.normalize,
    engine: str = "local",
    run_cloud=cloud.transcribe,
    total_segments: int | None = None,
) -> dict:
    """单段识别内部实现（调用方已持有 rec_id 锁）：转 wav → normalize → Stage 1 → Stage 2 → 句级声纹。"""
    rec = store.recording(db, rec_id)
    if rec is None:
        raise ValueError(f"没有这条录音：{rec_id}")
    seg_dir = paths.work_dir(rec_id) / "segments" / f"{seg_index:03d}"
    seg_dir.mkdir(parents=True, exist_ok=True)
    wav = seg_dir / "a.wav"
    err_file = seg_dir / "error.txt"
    err_file.unlink(missing_ok=True)

    def _update_db_progress(text: str) -> None:
        cur = store.recording(db, rec_id)
        if cur is None:
            return
        if cur["status"] == "recording":
            store.set_progress(db, rec_id, text)
        else:
            store.set_status(db, rec_id, "processing", progress=text)

    def emit_seg_progress() -> None:
        line = {"stage": "segment", "n": seg_index, **({"total": total_segments} if total_segments else {})}
        emit(line)
        text = f"分段识别 {seg_index}/{total_segments}" if total_segments else f"分段识别 第 {seg_index} 段"
        _update_db_progress(text)

    def sub_progress(stage, n=None, total=None):
        # 保持顶层展示为分段进度，同时向前端透出子阶段（若前端需要）
        emit_seg_progress()

    emit_seg_progress()
    convert(audio_path, wav)
    try:
        gain_db = normalize(wav)
    except Exception as e:
        _log(f"[{rec_id}][seg {seg_index}] normalize failed: {e}")
        gain_db = 0.0
    stage1 = run_stage1(wav, sub_progress, threshold_for(db, rec_id))
    limit = asr_chunk_for(db, rec_id)
    if limit:
        stage1 = {
            **stage1,
            "chunks_vad": stage1["chunks"],
            "chunks": chunks.split(
                stage1["chunks"],
                stage1.get("loudness_db") or [],
                stage1.get("loudness_step") or 0.1,
                limit,
            ),
        }
    stage1_path = seg_dir / "stage1.json"
    stage1_path.write_text(json.dumps(stage1, ensure_ascii=False))
    if engine == "assemblyai":
        raw = run_cloud(audio_path, sub_progress)
    else:
        raw = run_stage2(wav, stage1_path, sub_progress)
    (seg_dir / "raw.json").write_text(json.dumps(raw, ensure_ascii=False))

    spans = embed_candidate_spans(stage1, raw)
    span_vecs_count = 0
    if spans:
        try:
            span_vecs_count = _save_span_vectors(seg_dir, run_embed(wav, spans, sub_progress))
        except Exception as e:
            _log(f"[{rec_id}][seg {seg_index}] embed spans failed: {e}")
    else:
        (seg_dir / "span_vectors.json").write_text("{}")

    meta = {
        "index": seg_index,
        "audio_path": str(audio_path),
        "gain_db": gain_db,
        "engine": engine,
        "duration": stage1.get("duration", 0.0),
        "span_vectors": span_vecs_count,
    }
    (seg_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    for f in ("a.wav", "stage1.part.json", "raw.part.json", "spans.part.json", "vectors.part.json"):
        (seg_dir / f).unlink(missing_ok=True)
    return meta


def process_segment(
    rec_id: str,
    seg_index: int,
    audio_path: str,
    convert=convert,
    run_stage1=run_stage1,
    run_stage2=run_stage2,
    emit=emit_json,
    run_embed=run_embed,
    normalize=gain.normalize,
    engine: str | None = None,
    run_cloud=cloud.transcribe,
    total_segments: int | None = None,
) -> dict:
    """对录音的第 seg_index 段（1-based）运行 Stage 1 + Stage 2 + 句级声纹，结果写入 work/<id>/segments/<NNN>/。"""
    db = store.connect()
    lock = job_lock(rec_id)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        chosen = engine_for(db, rec_id, engine)
        meta = _process_segment_unlocked(
            db, rec_id, seg_index, audio_path,
            convert=convert, run_stage1=run_stage1, run_stage2=run_stage2,
            emit=emit, run_embed=run_embed, normalize=normalize,
            engine=chosen, run_cloud=run_cloud, total_segments=total_segments,
        )
        emit({"stage": "segment_done", "n": seg_index, **({"total": total_segments} if total_segments else {})})
        return meta
    except Exception as e:
        msg = str(e) or type(e).__name__
        _log(f"[{rec_id}][seg {seg_index}] failed: {msg}")
        seg_dir = paths.work_dir(rec_id) / "segments" / f"{seg_index:03d}"
        seg_dir.mkdir(parents=True, exist_ok=True)
        (seg_dir / "error.txt").write_text(msg)
        rec = store.recording(db, rec_id)
        if rec is not None and rec["status"] != "recording":
            store.set_status(db, rec_id, "failed", error=f"第 {seg_index} 段识别失败：{msg}")
        emit({"error": msg})
        raise
    finally:
        lock.close()


def stitch(
    rec_id: str,
    audio_paths: list[str] | None = None,
    convert=convert,
    run_stage1=run_stage1,
    run_stage2=run_stage2,
    emit=emit_json,
    run_embed=run_embed,
    normalize=gain.normalize,
    engine: str | None = None,
    run_cloud=cloud.transcribe,
    concat=segment.concat_audio,
    threshold: float = segment.CROSS_SEGMENT_THRESHOLD,
) -> int:
    """把一条录音的所有分段识别结果与音频拼接为完整录音，执行跨段说话人统一 + attribute() 归属 + 写库 + 生成文稿。
    若某些分段尚未识别（如崩溃恢复），会自动补跑该分段。"""
    db = store.connect()
    lock = job_lock(rec_id)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        rec = store.recording(db, rec_id)
        if rec is None:
            raise ValueError(f"没有这条录音：{rec_id}")
        work = paths.work_dir(rec_id)
        segs_root = work / "segments"
        chosen = engine_for(db, rec_id, engine)

        # 确定分段列表：优先用显式传入的 audio_paths；否则从 work/<id>/segments/ 扫描
        seg_entries: list[tuple[int, str | None]] = []
        if audio_paths:
            seg_entries = [(i, p) for i, p in enumerate(audio_paths, 1)]
        elif segs_root.exists():
            dirs = sorted((d for d in segs_root.iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name))
            for d in dirs:
                idx = int(d.name)
                mp = d / "meta.json"
                ap = json.loads(mp.read_text()).get("audio_path") if mp.exists() else None
                seg_entries.append((idx, ap))

        if not seg_entries:
            raise ValueError(f"{rec_id} 没有可拼接的分段")

        total = len(seg_entries)
        loaded_segments: list[dict] = []
        resolved_audios: list[Path] = []
        gains: list[tuple[float, float]] = []

        for idx, ap in seg_entries:
            seg_dir = segs_root / f"{idx:03d}"
            st1_path = seg_dir / "stage1.json"
            raw_path = seg_dir / "raw.json"
            if not (st1_path.exists() and raw_path.exists()):
                if not ap or not Path(ap).exists():
                    err_txt = (seg_dir / "error.txt").read_text().strip() if (seg_dir / "error.txt").exists() else "分段结果缺失"
                    raise RuntimeError(f"第 {idx} 段未完成识别：{err_txt}")
                _process_segment_unlocked(
                    db, rec_id, idx, ap,
                    convert=convert, run_stage1=run_stage1, run_stage2=run_stage2,
                    emit=emit, run_embed=run_embed, normalize=normalize,
                    engine=chosen, run_cloud=run_cloud, total_segments=total,
                )
            st1 = json.loads(st1_path.read_text())
            raw = json.loads(raw_path.read_text())
            sv_path = seg_dir / "span_vectors.json"
            sv = json.loads(sv_path.read_text()) if sv_path.exists() else {}
            meta_path = seg_dir / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            loaded_segments.append({"stage1": st1, "raw": raw, "span_vectors": sv})
            gains.append((float(st1.get("duration") or 0.0), float(meta.get("gain_db") or 0.0)))
            cand_audio = ap or meta.get("audio_path")
            if cand_audio and Path(cand_audio).exists():
                resolved_audios.append(Path(cand_audio))

        emit({"stage": "stitch"})
        store.set_status(db, rec_id, "processing", progress=PROGRESS_TEXT["stitch"])

        # 拼接音频文件为最终 recordings/<id>.m4a（若尚未生成）
        final_audio = Path(rec["audio_path"])
        if resolved_audios and not final_audio.exists():
            concat(resolved_audios, final_audio)

        # 合并 stage1 / raw / span_vectors 并做跨段说话人声纹聚类
        merged_stage1, merged_raw, merged_sv = segment.stitch_data(loaded_segments, threshold=threshold)
        work.mkdir(parents=True, exist_ok=True)
        (work / "stage1.json").write_text(json.dumps(merged_stage1, ensure_ascii=False))
        (work / "raw.json").write_text(json.dumps(merged_raw, ensure_ascii=False))
        if merged_sv:
            (work / "span_vectors.json").write_text(json.dumps(merged_sv))

        total_dur = sum(d for d, _ in gains)
        avg_gain = round(sum(d * g for d, g in gains) / total_dur, 2) if total_dur > 0 else 0.0
        store.set_gain(db, rec_id, avg_gain)

        emit({"stage": "attribute"})
        store.set_status(db, rec_id, "processing", progress=PROGRESS_TEXT["attribute"])
        n = _attribute_one(db, rec)
        store.set_engine(db, rec_id, chosen)
        store.bump_trev(db, rec_id)
        store.set_status(
            db, rec_id, "done",
            duration=rec["duration"] or merged_stage1["duration"],
            pipeline_version=PIPELINE_VERSION,
        )
        transcript.write(db, rec_id)

        # 最终音频已就绪后，清理临时分段 .aac 与中间目录
        if final_audio.exists():
            for p in resolved_audios:
                if p.resolve() != final_audio.resolve():
                    p.unlink(missing_ok=True)
        shutil.rmtree(segs_root, ignore_errors=True)

        emit({"stage": "done", "utterances": n})
        return n
    except Exception as e:
        msg = str(e) or type(e).__name__
        _log(f"[{rec_id}][stitch] failed: {msg}")
        if store.recording(db, rec_id) is not None:
            store.set_status(db, rec_id, "failed", error=msg)
        emit({"error": msg})
        raise
    finally:
        lock.close()


def embed_spans(rec_id: str, convert=convert, run_embed=run_embed, emit=emit_json,
                apply_gain=gain.apply) -> int:
    """给已转写的录音补算「未知」句子的声纹（早于这个功能的录音），然后重新归属。需要重新取出音频（几秒）。"""
    db = store.connect()
    rec = store.recording(db, rec_id)
    if rec is None:
        raise ValueError(f"没有这条录音：{rec_id}")
    work = paths.work_dir(rec_id)
    stage1 = json.loads((work / "stage1.json").read_text())
    raw = json.loads((work / "raw.json").read_text())
    spans = embed_candidate_spans(stage1, raw)
    n = 0
    if spans:
        wav = work / "a.wav"
        convert(rec["audio_path"], wav)
        g = store.gain(db, rec_id)
        if g > 0:                      # 和转写时放大同样的量，声纹才能和说话人样本比
            apply_gain(wav, g)
        try:
            emit({"stage": "voices"})
            n = _save_span_vectors(work, run_embed(wav, spans, lambda *a: None))
        finally:
            for f in ("a.wav", "spans.part.json", "vectors.part.json"):
                (work / f).unlink(missing_ok=True)
    reattribute([rec_id], emit=lambda _: None)
    emit({"stage": "done", "embedded": n})
    return n


def reattribute(ids, emit=emit_json) -> list[str]:
    """重新归属 + 命名（不跑模型，秒级）。ids 为空时处理所有已完成的录音。"""
    db = store.connect()
    t0 = time.time()
    if ids:
        recs = [r for r in (store.recording(db, i) for i in ids) if r is not None]
    else:
        recs = db.execute("select * from recordings where status = 'done' order by started_at").fetchall()
    done = []
    for rec in recs:
        work = paths.work_dir(rec["id"])
        if (work / "stage1.json").exists() and (work / "raw.json").exists():
            _attribute_one(db, rec)
            transcript.write(db, rec["id"])
            from murmur import cleanup                 # 晚导入：cleanup 依赖本模块的 emit_json
            cleanup.relabel(db, rec["id"])             # 起名之后，整理稿里的「未识别」也换成名字
            done.append(rec["id"])
    emit({"stage": "done", "recordings": len(done), "seconds": round(time.time() - t0, 2)})
    return done


def relabel_cleanup(ids, emit=emit_json) -> int:
    """给已有的整理稿补上后来起的名字。ids 为空 = 所有录音。"""
    from murmur import cleanup
    db = store.connect()
    rows = [i for i in ids] if ids else [r["id"] for r in db.execute("select id from recordings where status = 'done'")]
    n = sum(cleanup.relabel(db, i) for i in rows)
    emit({"stage": "done", "relabeled": n})
    return n


def _rec_of(db, uid: str):
    row = db.execute("select recording_id from utterances where id = ?", (uid,)).fetchone()
    if row is None:
        raise ValueError(f"没有这一句：{uid}")
    return row[0]


def edit_utterance(uid: str, text: str, emit=emit_json) -> None:
    """手动改一句的文字（存下来，以后重新归属也保留），并重写文稿。"""
    db = store.connect()
    rec = _rec_of(db, uid)
    store.apply_edit(db, uid, text)
    transcript.write(db, rec)
    emit({"stage": "done", "edited": uid})


def revert_utterance(uid: str, emit=emit_json) -> None:
    db = store.connect()
    rec = _rec_of(db, uid)
    store.revert_edit(db, uid)
    transcript.write(db, rec)
    emit({"stage": "done", "reverted": uid})


def delete_recording(rec_id: str, emit=emit_json) -> None:
    """删一条录音：数据库记录、录音文件、中间文件、文稿和整理稿。正在录或正在转写的不删（锁住的也不删）。"""
    db = store.connect()
    rec = store.recording(db, rec_id)
    if rec is None:
        raise ValueError(f"没有这条录音：{rec_id}")
    if rec["status"] in ("recording", "processing"):
        raise ValueError("这条录音正在录制或转写，先等它结束")
    lock = job_lock(rec_id)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError("这条录音还在转写，先等它结束")
    try:
        from murmur import cleanup                     # 晚导入：cleanup 依赖本模块的 emit_json
        files = [Path(rec["audio_path"]), transcript.path_for(rec["started_at"]), cleanup.path_for(rec["started_at"])]
        # 同时清理可能残留的分段 .aac 文件（rec-x.aac、rec-x.2.aac…）
        audio_p = Path(rec["audio_path"])
        base = audio_p.with_suffix("")
        aac1 = base.with_suffix(".aac")
        if aac1.exists():
            files.append(aac1)
        idx = 2
        while True:
            aac_n = base.parent / f"{base.name}.{idx}.aac"
            if not aac_n.exists():
                break
            files.append(aac_n)
            idx += 1
        store.delete_recording(db, rec_id)
        for f in files:
            f.unlink(missing_ok=True)
        shutil.rmtree(paths.work_dir(rec_id), ignore_errors=True)
    finally:
        lock.close()
    emit({"stage": "done", "deleted": rec_id})


def enroll(rec_id: str, label: str, name: str, emit=emit_json) -> None:
    db = store.connect()
    stage1 = json.loads((paths.work_dir(rec_id) / "stage1.json").read_text())
    speaker = stage1["speakers"].get(label)
    if speaker is None:
        raise ValueError(f"{rec_id} 里没有说话人 {label}")
    vectors = speaker.get("segment_vectors")
    if vectors is None:                       # 没有 segment_vectors 的旧阶段文件：退回用平均向量
        vectors = [speaker["vector"]] if speaker.get("vector") else []
    kept, skipped = voices.enroll(db, name, vectors, rec_id, label)
    voices.confirm(db, rec_id, label, name)
    emit({"enrolled": kept, "skipped": skipped, "name": name})
    reattribute(None, emit)


def forget(name: str, emit=emit_json) -> None:
    voices.forget(store.connect(), name)
    emit({"forgot": name})
    reattribute(None, emit)


def _on_term(signum, frame):
    """App 退出时发 SIGTERM：停掉阶段子进程再退出。状态留在 processing，App 下次启动会重新排队。"""
    if _child is not None and _child.poll() is None:
        _child.terminate()
    raise SystemExit(128 + signum)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="murmur")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("process")
    pr.add_argument("id")
    pr.add_argument("--vad", type=float)
    pr.add_argument("--chunk", type=float)
    pr.add_argument("--engine", choices=["local", "assemblyai"])
    ps = sub.add_parser("process-segment")
    ps.add_argument("id")
    ps.add_argument("index", type=int)
    ps.add_argument("audio")
    ps.add_argument("--total", type=int)
    ps.add_argument("--engine", choices=["local", "assemblyai"])
    st = sub.add_parser("stitch")
    st.add_argument("id")
    st.add_argument("audios", nargs="*")
    st.add_argument("--engine", choices=["local", "assemblyai"])
    sub.add_parser("reattribute").add_argument("ids", nargs="*")
    e = sub.add_parser("enroll")
    e.add_argument("id")
    e.add_argument("label")
    e.add_argument("name")
    sub.add_parser("forget").add_argument("name")
    sub.add_parser("embed-spans").add_argument("id")
    sub.add_parser("cleanup").add_argument("id")
    sub.add_parser("delete").add_argument("id")
    sub.add_parser("relabel-cleanup").add_argument("ids", nargs="*")
    ed = sub.add_parser("edit")
    ed.add_argument("id")
    ed.add_argument("text")
    sub.add_parser("revert-edit").add_argument("id")
    sub.add_parser("set-me").add_argument("name")
    sub.add_parser("import-voiceprints").add_argument("path")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _on_term)
    try:
        if args.cmd == "process":
            kw = {k: v for k, v in (("vad", args.vad), ("asr_chunk", args.chunk), ("engine", args.engine)) if v is not None}
            process(args.id, **kw)
        elif args.cmd == "process-segment":
            kw = {k: v for k, v in (("total_segments", args.total), ("engine", args.engine)) if v is not None}
            process_segment(args.id, args.index, args.audio, **kw)
        elif args.cmd == "stitch":
            kw = {k: v for k, v in (("engine", args.engine),) if v is not None}
            stitch(args.id, audio_paths=args.audios or None, **kw)
        elif args.cmd == "reattribute":
            reattribute(args.ids)
        elif args.cmd == "enroll":
            enroll(args.id, args.label, args.name)
        elif args.cmd == "forget":
            forget(args.name)
        elif args.cmd == "embed-spans":
            embed_spans(args.id)
        elif args.cmd == "set-me":
            voices.set_me(store.connect(), args.name)
            emit_json({"me": args.name})
        elif args.cmd == "relabel-cleanup":
            relabel_cleanup(args.ids)
        elif args.cmd == "edit":
            edit_utterance(args.id, args.text)
        elif args.cmd == "revert-edit":
            revert_utterance(args.id)
        elif args.cmd == "delete":
            delete_recording(args.id)
        elif args.cmd == "cleanup":
            from murmur import cleanup          # 晚导入：cleanup 依赖本模块的 emit_json
            cleanup.run(args.id)
        else:
            emit_json({"imported": voices.import_json(store.connect(), args.path)})
        return 0
    except Exception as e:
        if args.cmd not in ("process", "process-segment", "stitch", "cleanup"):  # 这些命令自己已经报过 error
            emit_json({"error": str(e) or type(e).__name__})
        return 1
