"""分段录音识别与跨段拼接（纯函数 + 音频无损拼接）。

录音期间每满 N 分钟（默认 5 分钟）切出一段音频并立即在后台串行跑完 Stage 1 + Stage 2 + 句级声纹；
录音结束后将所有分段的 stage1.json / raw.json / span_vectors.json 按实际段时长累加偏移拼接，
并基于 CAM++ 声纹向量做跨段说话人聚类统一为全局 S1/S2/...，再走标准 attribute() 归属与写库。"""
import math
import subprocess
from pathlib import Path

from murmur import paths
from murmur.attribute import person_score, span_key

CROSS_SEGMENT_THRESHOLD = 0.58


def _cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def _normalize_mean(vectors: list[list[float]], weights: list[float] | None = None) -> list[float] | None:
    if not vectors:
        return None
    dim = len(vectors[0])
    if weights is None:
        w = [1.0] * len(vectors)
    else:
        w = [max(float(x), 1e-6) for x in weights]
    total = sum(w)
    mean = [sum(wi * v[i] for wi, v in zip(w, vectors)) / total for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in mean))
    if not norm:
        return [round(x, 5) for x in mean]
    return [round(x / norm, 5) for x in mean]


def speaker_similarity(a: dict, b: dict) -> float:
    """计算两个说话人聚类的跨段声纹相似度（综合质心余弦与双向 Top-K 片段相似度）。"""
    va, vb = a.get("vector"), b.get("vector")
    if not va or not vb:
        return 0.0
    c_sim = _cosine(va, vb)
    sv_a = a.get("segment_vectors") or []
    sv_b = b.get("segment_vectors") or []
    if sv_a and sv_b:
        s_ab = person_score(va, sv_b)
        s_ba = person_score(vb, sv_a)
        return max(c_sim, (s_ab + s_ba) / 2.0)
    return c_sim


def unify_speakers(
    seg_stage1s: list[dict],
    offsets: list[float],
    threshold: float = CROSS_SEGMENT_THRESHOLD,
) -> tuple[dict, dict[tuple[int, str], str]]:
    """把各段的局部说话人 (seg_idx, local_label) 基于 CAM++ 声纹聚类合并为全局 S1/S2/...。

    同一分段内的两个局部说话人带 cannot-link 约束（不互相合并），避免把同段内已被 diarization
    区分开的两个人误合；跨段贪心凝聚合并最相似的说话人对，直到最大相似度 < threshold。
    """
    clusters: list[dict] = []
    for seg_idx, (st1, off) in enumerate(zip(seg_stage1s, offsets)):
        turns = st1.get("turns") or []
        first_by_label: dict[str, float] = {}
        for t in turns:
            sp = t["speaker"]
            t_abs = t["start"] + off
            if sp not in first_by_label or t_abs < first_by_label[sp]:
                first_by_label[sp] = t_abs
        for label, info in (st1.get("speakers") or {}).items():
            seg_vecs = [list(v) for v in (info.get("segment_vectors") or [])]
            vec = list(info["vector"]) if info.get("vector") else None
            if vec is None and seg_vecs:
                vec = _normalize_mean(seg_vecs)
            clusters.append({
                "members": [(seg_idx, label)],
                "segs_seen": {seg_idx},
                "seconds": float(info.get("seconds") or 0.0),
                "segment_vectors": seg_vecs,
                "vector": vec,
                "first_start": first_by_label.get(label, off),
            })

    # 单段无需跨段聚类
    if len(seg_stage1s) > 1:
        while len(clusters) > 1:
            best_pair = None
            best_sim = -1.0
            for i in range(len(clusters)):
                ci = clusters[i]
                if not ci["vector"]:
                    continue
                for j in range(i + 1, len(clusters)):
                    cj = clusters[j]
                    if not cj["vector"]:
                        continue
                    if not ci["segs_seen"].isdisjoint(cj["segs_seen"]):
                        continue
                    sim = speaker_similarity(ci, cj)
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (i, j)
            if best_pair is None or best_sim < threshold:
                break
            i, j = best_pair
            ci, cj = clusters[i], clusters.pop(j)
            ci["members"].extend(cj["members"])
            ci["segs_seen"] |= cj["segs_seen"]
            old_sec, add_sec = ci["seconds"], cj["seconds"]
            ci["seconds"] = old_sec + add_sec
            ci["first_start"] = min(ci["first_start"], cj["first_start"])
            ci["segment_vectors"].extend(cj["segment_vectors"])
            if ci["segment_vectors"]:
                ci["vector"] = _normalize_mean(ci["segment_vectors"])
            else:
                ci["vector"] = _normalize_mean([ci["vector"], cj["vector"]], [max(old_sec, 0.1), max(add_sec, 0.1)])

    clusters.sort(key=lambda c: (c["first_start"], -c["seconds"]))
    merged_speakers: dict[str, dict] = {}
    label_map: dict[tuple[int, str], str] = {}
    for idx, c in enumerate(clusters, 1):
        glabel = f"S{idx}"
        for m in c["members"]:
            label_map[m] = glabel
        merged_speakers[glabel] = {
            "seconds": round(c["seconds"], 1),
            "segments": len(c["segment_vectors"]),
            "vector": c["vector"],
            "segment_vectors": c["segment_vectors"],
        }
    return merged_speakers, label_map


def stitch_data(
    segments: list[dict],
    threshold: float = CROSS_SEGMENT_THRESHOLD,
) -> tuple[dict, dict, dict]:
    """合并多段识别结果：[{"stage1": ..., "raw": ..., "span_vectors": ...}, ...]
    返回 (stage1, raw, span_vectors)。"""
    if not segments:
        raise ValueError("没有可拼接的分段数据")

    offsets: list[float] = []
    acc = 0.0
    for seg in segments:
        offsets.append(acc)
        acc += float(seg["stage1"].get("duration") or 0.0)

    seg_stage1s = [seg["stage1"] for seg in segments]
    merged_speakers, label_map = unify_speakers(seg_stage1s, offsets, threshold=threshold)

    has_chunks_vad = any("chunks_vad" in st1 for st1 in seg_stage1s)
    merged_chunks: list[list[float]] = []
    merged_chunks_vad: list[list[float]] = []
    merged_turns: list[dict] = []
    merged_loudness: list[float] = []
    merged_raw_chunks: list[dict] = []
    merged_span_vectors: dict[str, list[float]] = {}

    for seg_idx, (seg, off) in enumerate(zip(segments, offsets)):
        st1 = seg["stage1"]
        for s, e in st1.get("chunks") or []:
            merged_chunks.append([round(s + off, 2), round(e + off, 2)])
        if has_chunks_vad:
            for s, e in st1.get("chunks_vad", st1.get("chunks") or []):
                merged_chunks_vad.append([round(s + off, 2), round(e + off, 2)])
        for t in st1.get("turns") or []:
            glabel = label_map.get((seg_idx, t["speaker"]), t["speaker"])
            merged_turns.append({
                "start": round(t["start"] + off, 2),
                "end": round(t["end"] + off, 2),
                "speaker": glabel,
            })
        merged_loudness.extend(st1.get("loudness_db") or [])

        raw = seg.get("raw") or {}
        for c in raw.get("chunks") or []:
            merged_raw_chunks.append({
                "start": round(c["start"] + off, 2),
                "end": round(c["end"] + off, 2),
                "text": c.get("text", ""),
                "items": [
                    {
                        "start": round(it["start"] + off, 2),
                        "end": round(it["end"] + off, 2),
                        "from": it["from"],
                        "to": it["to"],
                    }
                    for it in (c.get("items") or [])
                ],
            })

        for k, vec in (seg.get("span_vectors") or {}).items():
            if not vec:
                continue
            local_start = int(k) / 1000.0
            new_key = span_key(round(local_start + off, 2))
            merged_span_vectors[new_key] = vec

    first_st1 = seg_stage1s[0]
    merged_stage1: dict = {
        "duration": round(acc, 2),
        "vad_threshold": first_st1.get("vad_threshold", paths.VAD_FALLBACK),
        "chunks": merged_chunks,
        "turns": merged_turns,
        "speakers": merged_speakers,
        "loudness_step": first_st1.get("loudness_step", 0.1),
        "loudness_db": merged_loudness,
    }
    if has_chunks_vad:
        merged_stage1["chunks_vad"] = merged_chunks_vad

    return merged_stage1, {"chunks": merged_raw_chunks}, merged_span_vectors


def concat_audio(audio_paths: list[Path], output_path: Path, ffmpeg_bin: str | None = None) -> None:
    """无损拼接分段音频到 output_path（.m4a）。

    ADTS .aac（LiveAudioFile 写入的格式）直接按帧字节首尾相接再 remux 为 m4a，
    可避免 ffmpeg concat demuxer 对 VBR ADTS 估算时长偏差导致播放器跳转偏移；
    其他封装格式走 ffmpeg concat demuxer -c copy。"""
    if not audio_paths:
        raise ValueError("没有可拼接的分段音频")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = output_path.parent / f".{output_path.stem}.concat.txt"
    joined_aac = output_path.parent / f".{output_path.stem}.joined.aac"
    tmp_out = output_path.parent / f".{output_path.stem}.tmp{output_path.suffix or '.m4a'}"
    ff = ffmpeg_bin or paths.ffmpeg()
    try:
        all_aac = all(p.suffix.lower() == ".aac" for p in audio_paths)
        if all_aac:
            with joined_aac.open("wb") as dst:
                for p in audio_paths:
                    with p.open("rb") as src:
                        while True:
                            buf = src.read(1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
            cmd = [
                ff, "-v", "error", "-nostdin", "-y",
                "-i", str(joined_aac),
                "-c", "copy",
                "-bsf:a", "aac_adtstoasc",
                str(tmp_out),
            ]
        else:
            lines = []
            for p in audio_paths:
                escaped = str(p.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                ff, "-v", "error", "-nostdin", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-c", "copy",
                str(tmp_out),
            ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg 拼接音频失败：" + r.stderr.strip()[-300:])
        tmp_out.replace(output_path)
    finally:
        list_file.unlink(missing_ok=True)
        joined_aac.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
