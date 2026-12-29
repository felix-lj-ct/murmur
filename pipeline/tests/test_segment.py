"""分段录音识别与跨段拼接测试：时间戳偏移、loudness 拼接、跨段说话人聚类、单段兼容、失败处理与补跑。"""
import json
import math
from pathlib import Path

import pytest

from murmur import paths, run, segment, store


def _unit(vals):
    n = math.sqrt(sum(x * x for x in vals))
    return [round(x / n, 5) for x in vals]


def _make_seg(duration, speakers, turns, chunks, raw_chunks, loudness_db, span_vectors=None, chunks_vad=None):
    st1 = {
        "duration": duration,
        "vad_threshold": 0.25,
        "chunks": chunks,
        "turns": turns,
        "speakers": speakers,
        "loudness_step": 0.1,
        "loudness_db": loudness_db,
    }
    if chunks_vad is not None:
        st1["chunks_vad"] = chunks_vad
    return {
        "stage1": st1,
        "raw": {"chunks": raw_chunks},
        "span_vectors": span_vectors or {},
    }


def test_unify_speakers_merges_same_voice_across_segments_and_keeps_same_segment_apart():
    alice_1 = _unit([1.0, 0.0, 0.0, 0.0])
    alice_2 = _unit([0.96, 0.28, 0.0, 0.0])      # cos ~ 0.96 with alice_1
    bob_1 = _unit([0.0, 1.0, 0.0, 0.0])
    bob_2 = _unit([0.0, 0.98, 0.2, 0.0])         # cos ~ 0.98 with bob_1
    carol_2 = _unit([0.0, 0.0, 0.0, 1.0])        # new speaker in seg 2

    seg1 = {
        "duration": 300.0,
        "turns": [
            {"start": 1.0, "end": 5.0, "speaker": "S1"},
            {"start": 6.0, "end": 10.0, "speaker": "S2"},
        ],
        "speakers": {
            "S1": {"seconds": 4.0, "segments": 1, "vector": alice_1, "segment_vectors": [alice_1]},
            "S2": {"seconds": 4.0, "segments": 1, "vector": bob_1, "segment_vectors": [bob_1]},
        },
    }
    # 在第 2 段里 Bob 成了 S1，Alice 成了 S2，新来的 Carol 是 S3
    seg2 = {
        "duration": 120.0,
        "turns": [
            {"start": 2.0, "end": 8.0, "speaker": "S1"},
            {"start": 9.0, "end": 15.0, "speaker": "S2"},
            {"start": 20.0, "end": 25.0, "speaker": "S3"},
        ],
        "speakers": {
            "S1": {"seconds": 6.0, "segments": 1, "vector": bob_2, "segment_vectors": [bob_2]},
            "S2": {"seconds": 6.0, "segments": 1, "vector": alice_2, "segment_vectors": [alice_2]},
            "S3": {"seconds": 5.0, "segments": 1, "vector": carol_2, "segment_vectors": [carol_2]},
        },
    }

    merged, lmap = segment.unify_speakers([seg1, seg2], [0.0, 300.0])
    assert len(merged) == 3
    # Alice 在两段映射到同一个全局标签
    assert lmap[(0, "S1")] == lmap[(1, "S2")]
    # Bob 在两段映射到同一个全局标签
    assert lmap[(0, "S2")] == lmap[(1, "S1")]
    # 三人标签互不相同
    assert len({lmap[(0, "S1")], lmap[(0, "S2")], lmap[(1, "S3")]}) == 3
    # 全局按首次出现时间编号：Alice=S1, Bob=S2, Carol=S3
    assert lmap[(0, "S1")] == "S1"
    assert lmap[(0, "S2")] == "S2"
    assert lmap[(1, "S3")] == "S3"
    assert merged["S1"]["seconds"] == 10.0
    assert merged["S1"]["segments"] == 2
    assert len(merged["S1"]["segment_vectors"]) == 2
    assert merged["S2"]["seconds"] == 10.0
    assert merged["S3"]["seconds"] == 5.0


def test_unify_speakers_cannot_link_within_same_segment():
    # 同一段里的 S1 和 S2 即使向量很接近也不应被合并
    v1 = _unit([1.0, 0.0, 0.0])
    v2 = _unit([0.99, 0.14, 0.0])
    seg1 = {
        "duration": 300.0,
        "turns": [{"start": 1.0, "end": 3.0, "speaker": "S1"}, {"start": 4.0, "end": 6.0, "speaker": "S2"}],
        "speakers": {
            "S1": {"seconds": 2.0, "segments": 1, "vector": v1, "segment_vectors": [v1]},
            "S2": {"seconds": 2.0, "segments": 1, "vector": v2, "segment_vectors": [v2]},
        },
    }
    seg2 = {
        "duration": 60.0,
        "turns": [{"start": 1.0, "end": 3.0, "speaker": "S1"}],
        "speakers": {
            "S1": {"seconds": 2.0, "segments": 1, "vector": v1, "segment_vectors": [v1]},
        },
    }
    merged, lmap = segment.unify_speakers([seg1, seg2], [0.0, 300.0])
    assert len(merged) == 2
    assert lmap[(0, "S1")] != lmap[(0, "S2")]
    assert lmap[(1, "S1")] == lmap[(0, "S1")]


def test_stitch_data_offsets_timestamps_loudness_and_span_vectors():
    va = _unit([1.0, 0.0])
    vb = _unit([0.0, 1.0])
    seg1 = _make_seg(
        duration=300.0,
        speakers={"S1": {"seconds": 5.0, "segments": 1, "vector": va, "segment_vectors": [va]}},
        turns=[{"start": 1.0, "end": 6.0, "speaker": "S1"}],
        chunks=[[1.0, 6.0]],
        raw_chunks=[{
            "start": 1.0, "end": 6.0, "text": "你好。",
            "items": [{"start": 1.0, "end": 3.0, "from": 0, "to": 3}],
        }],
        loudness_db=[-20.0, -21.0],
        span_vectors={"1000": va},
        chunks_vad=[[0.5, 6.5]],
    )
    seg2 = _make_seg(
        duration=120.5,
        speakers={
            "S1": {"seconds": 4.0, "segments": 1, "vector": vb, "segment_vectors": [vb]},
            "S2": {"seconds": 3.0, "segments": 1, "vector": va, "segment_vectors": [va]},
        },
        turns=[
            {"start": 2.0, "end": 6.0, "speaker": "S1"},
            {"start": 10.0, "end": 13.0, "speaker": "S2"},
        ],
        chunks=[[2.0, 13.0]],
        raw_chunks=[{
            "start": 2.0, "end": 13.0, "text": "收到。好的。",
            "items": [
                {"start": 2.0, "end": 5.0, "from": 0, "to": 3},
                {"start": 10.0, "end": 12.5, "from": 3, "to": 6},
            ],
        }],
        loudness_db=[-22.0, -23.0, -24.0],
        span_vectors={"2000": vb, "10000": va},
    )

    st1, raw, sv = segment.stitch_data([seg1, seg2])
    assert st1["duration"] == 420.5
    assert st1["chunks"] == [[1.0, 6.0], [302.0, 313.0]]
    assert st1["chunks_vad"] == [[0.5, 6.5], [302.0, 313.0]]
    assert st1["loudness_db"] == [-20.0, -21.0, -22.0, -23.0, -24.0]
    assert st1["turns"] == [
        {"start": 1.0, "end": 6.0, "speaker": "S1"},
        {"start": 302.0, "end": 306.0, "speaker": "S2"},
        {"start": 310.0, "end": 313.0, "speaker": "S1"},
    ]
    assert raw["chunks"][1]["start"] == 302.0
    assert raw["chunks"][1]["end"] == 313.0
    assert raw["chunks"][1]["items"][0]["start"] == 302.0
    assert raw["chunks"][1]["items"][1]["start"] == 310.0
    assert raw["chunks"][1]["items"][1]["end"] == 312.5
    assert set(sv.keys()) == {"1000", "302000", "310000"}
    assert sv["302000"] == vb
    assert sv["310000"] == va


def test_stitch_single_segment_preserves_data():
    va = _unit([1.0, 0.0])
    seg1 = _make_seg(
        duration=45.0,
        speakers={"S1": {"seconds": 10.0, "segments": 1, "vector": va, "segment_vectors": [va]}},
        turns=[{"start": 2.0, "end": 12.0, "speaker": "S1"}],
        chunks=[[2.0, 12.0]],
        raw_chunks=[{
            "start": 2.0, "end": 12.0, "text": "短录音测试。",
            "items": [{"start": 2.0, "end": 11.0, "from": 0, "to": 6}],
        }],
        loudness_db=[-20.0] * 10,
        span_vectors={"2000": va},
    )
    st1, raw, sv = segment.stitch_data([seg1])
    assert st1["duration"] == 45.0
    assert st1["turns"] == [{"start": 2.0, "end": 12.0, "speaker": "S1"}]
    assert raw["chunks"][0]["text"] == "短录音测试。"
    assert sv == {"2000": va}


def test_process_segment_and_stitch_end_to_end(murmur_home):
    home = murmur_home
    db = store.connect()
    rec_id = "rec-20261229-100000"
    final_audio = home / "recordings" / f"{rec_id}.m4a"
    final_audio.parent.mkdir(parents=True, exist_ok=True)
    seg1_audio = home / "recordings" / f"{rec_id}.aac"
    seg2_audio = home / "recordings" / f"{rec_id}.2.aac"
    seg1_audio.write_bytes(b"fake-aac-1")
    seg2_audio.write_bytes(b"fake-aac-2")
    store.add_recording(db, rec_id, "2026-12-29T10:00:00+08:00", str(final_audio), status="recording")

    va = _unit([1.0, 0.0, 0.0, 0.0])
    vb = _unit([0.0, 1.0, 0.0, 0.0])

    def fake_convert(src, wav):
        wav.write_bytes(b"wav")

    def fake_stage1(wav, progress, threshold):
        seg_num = int(wav.parent.name)
        if seg_num == 1:
            return {
                "duration": 300.0, "vad_threshold": threshold,
                "chunks": [[1.0, 5.0]],
                "turns": [{"start": 1.0, "end": 5.0, "speaker": "S1"}],
                "speakers": {"S1": {"seconds": 4.0, "segments": 1, "vector": va, "segment_vectors": [va]}},
                "loudness_step": 0.1, "loudness_db": [-20.0] * 3000,
            }
        return {
            "duration": 120.0, "vad_threshold": threshold,
            "chunks": [[2.0, 8.0]],
            "turns": [
                {"start": 2.0, "end": 5.0, "speaker": "S1"},
                {"start": 5.0, "end": 8.0, "speaker": "S2"},
            ],
            "speakers": {
                "S1": {"seconds": 3.0, "segments": 1, "vector": vb, "segment_vectors": [vb]},
                "S2": {"seconds": 3.0, "segments": 1, "vector": va, "segment_vectors": [va]},
            },
            "loudness_step": 0.1, "loudness_db": [-20.0] * 1200,
        }

    def fake_stage2(wav, stage1_path, progress):
        seg_num = int(wav.parent.name)
        if seg_num == 1:
            return {"chunks": [{"start": 1.0, "end": 5.0, "text": "第一段开始。",
                                "items": [{"start": 1.0, "end": 4.5, "from": 0, "to": 6}]}]}
        return {"chunks": [{"start": 2.0, "end": 8.0, "text": "第二段接话。继续说。",
                            "items": [
                                {"start": 2.0, "end": 4.8, "from": 0, "to": 6},
                                {"start": 5.2, "end": 7.8, "from": 6, "to": 10},
                            ]}]}

    def fake_embed(wav, spans, progress):
        seg_num = int(wav.parent.name)
        out = []
        for s, e in spans:
            vec = va if (seg_num == 1 or s >= 5.0) else vb
            out.append({"start": s, "end": e, "vector": vec})
        return out

    def fake_concat(audio_paths, output_path):
        output_path.write_bytes(b"".join(p.read_bytes() for p in audio_paths))

    events = []
    # 录音中跑第 1 段：数据库 status 应保持 recording
    run.process_segment(
        rec_id, 1, str(seg1_audio),
        convert=fake_convert, run_stage1=fake_stage1, run_stage2=fake_stage2,
        run_embed=fake_embed, normalize=lambda w: 4.0, emit=events.append,
    )
    assert store.recording(db, rec_id)["status"] == "recording"
    assert (paths.work_dir(rec_id) / "segments" / "001" / "stage1.json").exists()

    # 录音结束，进入 queued，跑第 2 段并拼接
    store.set_status(db, rec_id, "queued")
    run.process_segment(
        rec_id, 2, str(seg2_audio), total_segments=2,
        convert=fake_convert, run_stage1=fake_stage1, run_stage2=fake_stage2,
        run_embed=fake_embed, normalize=lambda w: 2.0, emit=events.append,
    )
    n = run.stitch(
        rec_id, audio_paths=[str(seg1_audio), str(seg2_audio)],
        concat=fake_concat, emit=events.append,
    )
    assert n == 3
    rec = store.recording(db, rec_id)
    assert rec["status"] == "done"
    assert rec["duration"] == 420.0
    assert final_audio.exists()
    assert final_audio.read_bytes() == b"fake-aac-1fake-aac-2"
    # 临时分段文件与中间目录已清理
    assert not seg1_audio.exists()
    assert not seg2_audio.exists()
    assert not (paths.work_dir(rec_id) / "segments").exists()
    # 标准 work/<id>/stage1.json 与 raw.json 已落盘，支持后续 reattribute / enroll
    assert (paths.work_dir(rec_id) / "stage1.json").exists()
    assert (paths.work_dir(rec_id) / "raw.json").exists()

    utts = db.execute("select start, speaker_label, text from utterances where recording_id = ? order by start",
                      (rec_id,)).fetchall()
    assert [(u["start"], u["speaker_label"], u["text"]) for u in utts] == [
        (1.0, "S1", "第一段开始。"),
        (302.0, "S2", "第二段接话。"),
        (305.2, "S1", "继续说。"),
    ]
    assert any(e.get("stage") == "stitch" for e in events)
    assert any(e.get("stage") == "done" and e.get("utterances") == 3 for e in events)


def test_stitch_recovers_unprocessed_segment_and_marks_failed_on_error(murmur_home):
    home = murmur_home
    db = store.connect()
    rec_id = "rec-20261229-110000"
    final_audio = home / "recordings" / f"{rec_id}.m4a"
    final_audio.parent.mkdir(parents=True, exist_ok=True)
    seg1_audio = home / "recordings" / f"{rec_id}.aac"
    seg1_audio.write_bytes(b"aac")
    store.add_recording(db, rec_id, "2026-12-29T11:00:00+08:00", str(final_audio), status="queued")

    def boom(src, wav):
        raise RuntimeError("损坏的音频")

    events = []
    with pytest.raises(RuntimeError, match="损坏的音频"):
        run.stitch(rec_id, audio_paths=[str(seg1_audio)], convert=boom, emit=events.append)

    rec = store.recording(db, rec_id)
    assert rec["status"] == "failed"
    assert "损坏的音频" in (rec["error"] or "")
    assert any("error" in e for e in events)
