import Foundation
import Testing
@testable import Murmur

final class FakeAudio: AudioRecording, @unchecked Sendable {
    var started: URL?
    var device: InputDevice?
    var source: AudioSource?
    var stopped = 0
    var power: Float = -20
    func start(url: URL, device: InputDevice?, source: AudioSource) throws {
        started = url
        self.device = device
        self.source = source
        FileManager.default.createFile(atPath: url.path, contents: Data())
    }
    func stop() { stopped += 1 }
    /// 异步停止要等多久（测试里模拟「文件尾还没写完」）
    var stopDelay: Duration = .zero
    func stopAsync() async {
        try? await Task.sleep(for: stopDelay)
        stopped += 1
    }
    func averagePower() -> Float { power }
}

@MainActor
func makeRecorder() throws -> (Recorder, FakeAudio, RecordingStore, [String]) {
    let home = FileManager.default.temporaryDirectory.appendingPathComponent("murmur-rec-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
    let store = try RecordingStore(path: home.appendingPathComponent("murmur.sqlite").path)
    let audio = FakeAudio()
    var t = Date(timeIntervalSince1970: 1_793_325_600)    // 2026-10-30 02:00 UTC
    let r = Recorder(store: store, home: home, audio: audio, now: { defer { t += 90 }; return t })
    return (r, audio, store, [])
}

@MainActor @Test func startRecordsThenStopQueues() throws {
    let (r, audio, store, _) = try makeRecorder()
    var finished: [String] = []
    r.onFinished = { finished.append($0) }
    try r.start()
    guard case .recording = r.state else { Issue.record("not recording"); return }
    let id = try #require(r.currentId)
    #expect(id.hasPrefix("rec-2026103"))
    #expect(audio.started?.lastPathComponent == "\(id).m4a")
    #expect(try store.recording(id: id)?.status == .recording)
    r.stop()
    #expect(r.state == .idle && audio.stopped == 1 && finished == [id])
    let rec = try #require(try store.recording(id: id))
    #expect(rec.status == .queued && rec.duration == 90)
}

@MainActor @Test func doubleStartIgnoredAndStopWhenIdleIgnored() throws {
    let (r, audio, store, _) = try makeRecorder()
    r.stop()
    #expect(audio.stopped == 0)
    try r.start()
    try r.start()
    #expect(try store.recordings().count == 1)
}

@MainActor @Test func levelsKeepLast40() throws {
    let (r, audio, _, _) = try makeRecorder()
    try r.start()
    for i in 0..<50 { audio.power = i < 45 ? -60 : 0; r.sampleLevel() }
    #expect(r.levels.count == 40)
    #expect(r.level == 1 && r.levels.first == 0)
}

@MainActor @Test func leftoverRecordingRowsAreQueuedOnLaunch() throws {
    let (r, _, store, _) = try makeRecorder()
    let file = r.home.appendingPathComponent("recordings/rec-a.m4a")
    try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    FileManager.default.createFile(atPath: file.path, contents: Data([1]))
    try store.insertRecording(id: "rec-a", startedAt: "2026-10-30T10:00:00+08:00", audioPath: file.path, status: "recording")
    try store.insertRecording(id: "rec-b", startedAt: "2026-10-30T11:00:00+08:00", audioPath: "/nope.m4a", status: "recording")
    r.recoverOnLaunch()
    #expect(try store.recording(id: "rec-a")?.status == .queued)
    #expect(try store.recording(id: "rec-b")?.status == .failed)
}

/// 录到一半 App 崩了：只有边录边写的 .aac，没有 m4a。下次启动转成 m4a 再转写，不丢。
@MainActor @Test func crashedRecordingIsRecoveredFromTheLiveFile() throws {
    let (r, _, store, _) = try makeRecorder()
    let file = r.home.appendingPathComponent("recordings/rec-c.m4a")
    try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    let w = try LiveAudioFile(finalURL: file)
    try w.write([Float](repeating: 0.1, count: AudioMixer.rate))
    w.close()
    try store.insertRecording(id: "rec-c", startedAt: "2026-10-30T12:00:00+08:00", audioPath: file.path, status: "recording")
    r.recoverOnLaunch()
    let rec = try #require(try store.recording(id: "rec-c"))
    #expect(rec.status == .queued && rec.audioPath == file.path)
    #expect(FileManager.default.fileExists(atPath: file.path))
}

@MainActor @Test func stopUsesTheFinalizedPath() async throws {
    let (r, _, store, _) = try makeRecorder()
    let kept = URL(fileURLWithPath: "/tmp/kept.aac")
    r.finalizeAudio = { _ in kept }                                    // 转 m4a 失败、保留 .aac 的情况
    try r.start()
    let id = try #require(r.currentId)
    await r.stopAsync()
    #expect(try store.recording(id: id)?.audioPath == kept.path)
}

@MainActor @Test func quietInputRaisesAHintOnlyAfterAFullWindow() throws {
    let (r, audio, _, _) = try makeRecorder()
    try r.start()
    audio.power = -50
    for _ in 0..<(LevelHint.windowSamples - 1) { r.sampleLevel() }
    #expect(r.levelWarning == false)                         // 不到 30 秒：还不下结论
    r.sampleLevel()
    #expect(r.levelWarning == true)                          // 整整 30 秒最响的也没过 -35 dB
    audio.power = -20                                        // 开口说话了：提示消失
    r.sampleLevel()
    #expect(r.levelWarning == false)
}

@MainActor @Test func normalLevelNeverWarnsAndTheHintResetsBetweenRecordings() throws {
    let (r, audio, _, _) = try makeRecorder()
    try r.start()
    audio.power = -22
    for _ in 0..<(LevelHint.windowSamples * 2) { r.sampleLevel() }
    #expect(r.levelWarning == false)
    audio.power = -60
    for _ in 0..<LevelHint.windowSamples { r.sampleLevel() }
    #expect(r.levelWarning == true)
    r.stop()
    #expect(r.levelWarning == false)
    try r.start()
    #expect(r.levelWarning == false)
}

@Test func gainNoteAppearsOnlyForClearlyAmplifiedRecordings() {
    #expect(Format.gainNote(20) == "录音音量偏小，已自动放大 20 dB 后转写。建议把系统的输入音量调高，转写会更准。")
    #expect(Format.gainNote(5.9) == nil)
    #expect(Format.gainNote(0) == nil)
}

@Test func storedGainIsReadFromMeta() throws {
    let s = try tempStore()
    #expect(try s.gainDb(id: "r") == 0)
    try s.db.execute("insert into meta values ('gain:r', '20.0')")
    #expect(try s.gainDb(id: "r") == 20)
}


@MainActor @Test func stopAsyncDoesNotBlockAndFinishesTheRecording() async throws {
    let (r, audio, store, _) = try makeRecorder()
    var finished: [String] = []
    r.onFinished = { finished.append($0) }
    audio.stopDelay = .milliseconds(300)
    try r.start()
    let id = try #require(r.currentId)
    let task = Task { await r.stopAsync() }
    try await Task.sleep(for: .milliseconds(100))
    // 文件还在收尾：主线程没被卡住（这里能跑到），录音按钮已经不是「录音中」，也不会再开始新录音
    #expect(r.state == .finishing && !r.isRecording && finished.isEmpty)
    await task.value
    #expect(r.state == .idle && finished == [id] && audio.stopped == 1)
    #expect(try store.recording(id: id)?.status == .queued)
}

@MainActor @Test func toggleWhileRecordingStopsViaTheAsyncPath() async throws {
    let (r, audio, _, _) = try makeRecorder()
    try r.start()
    await r.toggle()
    #expect(r.state == .idle && audio.stopped == 1)
}


@MainActor @Test func systemAudioRecordingUsesNoMicAndRecordsItsSource() throws {
    let (r, audio, store, _) = try makeRecorder()
    r.preferredSource = .system
    r.preferredInput = InputDevice(id: "mic-1", name: "耳机")      // 选了麦克风也不该用
    try r.start()
    let id = try #require(r.currentId)
    #expect(audio.source == .system && audio.device == nil)
    #expect(r.activeDevice == AudioSource.system.pseudoDevice && r.deviceNotice == nil)
    #expect(try store.source(id: id) == .system)
    #expect(try store.device(id: id) == AudioSource.system.pseudoDevice)    // 灵敏度等按这个「设备」记
}

@MainActor @Test func bothSourcesStillUseTheChosenMic() throws {
    let (r, audio, store, _) = try makeRecorder()
    r.inputDevices = { [InputDevice(id: "mic-1", name: "耳机")] }
    r.preferredInput = InputDevice(id: "mic-1", name: "耳机")
    r.preferredSource = .both
    try r.start()
    #expect(audio.source == .both && audio.device?.id == "mic-1")
    #expect(try store.source(id: try #require(r.currentId)) == .both)
}

@MainActor @Test func micOnlyIsTheDefaultAndStaysMicOnly() throws {
    let (r, audio, store, _) = try makeRecorder()
    try r.start()
    #expect(audio.source == .mic)
    #expect(try store.source(id: try #require(r.currentId)) == .mic)
}

@Test func sourcesKnowWhatTheyNeed() {
    #expect(AudioSource.mic.usesMic && !AudioSource.mic.usesSystem)
    #expect(!AudioSource.system.usesMic && AudioSource.system.usesSystem)
    #expect(AudioSource.both.usesMic && AudioSource.both.usesSystem)
    #expect(AudioSource.mic.echoHint == nil && AudioSource.system.echoHint == nil && AudioSource.both.echoHint != nil)
}

@Test func audioSourceIsSavedInTheConfig() throws {
    let home = try tempDir()
    var c = AppConfig.load(home: home)
    #expect(c.audioSource == .mic)
    c.audioSource = .both
    try c.save()
    #expect(AppConfig.load(home: home).audioSource == .both)
}

@Test func liveAudioFileRotatesSegmentsWithoutDroppingSamples() throws {
    let dir = try tempDir()
    let finalURL = dir.appendingPathComponent("rec-rot.m4a")
    let w = try LiveAudioFile(finalURL: finalURL)
    let halfSec = [Float](repeating: 0.1, count: AudioMixer.rate / 2)
    try w.write(halfSec)
    let first = try #require(try w.rotateSegment())
    #expect(first.index == 1 && first.url == LiveAudioFile.segmentURL(finalURL, 1))
    #expect(w.currentSegmentIndex == 2 && w.currentSegmentSamples == 0)
    try w.write(halfSec)
    w.close()
    let parts = LiveAudioFile.segments(for: finalURL)
    #expect(parts.count == 2)
    #expect(w.samplesWritten == AudioMixer.rate)
}

@Test func silenceRotatorDelaysWhileSpeakingAndSplitsOnPause() {
    let rate = 1000
    var r = SilenceSegmentRotator(targetDuration: 5.0, graceDuration: 3.0, minSilenceDuration: 0.4,
                                  frameDuration: 0.05, sampleRate: rate)
    let speech = [Float](repeating: 0.15, count: 250)     // ~ -16.5 dBFS
    let quiet = [Float](repeating: 0.0002, count: 250)   // ~ -74 dBFS

    // 0s..5.5s 一直在说话：满 5s 后进入等待静音状态，但不切段
    var segSamples = 0
    for _ in 0..<22 {
        let split = r.checkSplit(speech[...], currentSegmentSamples: segSamples)
        #expect(split == nil)
        segSamples += speech.count
    }
    #expect(r.waitingForSilence == true)

    // 0.25s 静音还不够 0.40s，不切段
    #expect(r.checkSplit(quiet[...], currentSegmentSamples: segSamples) == nil)
    segSamples += quiet.count

    // 再来 0.25s 静音（累计达 0.40s）：在静音点切段（切点为本块内第 150 个采样）
    let split = r.checkSplit(quiet[...], currentSegmentSamples: segSamples)
    #expect(split == 150)
    r.didRotate()
    #expect(r.waitingForSilence == false && r.consecutiveSilentSamples == 0)
}

@Test func silenceRotatorForcesSplitAtHardCapWhenSpeakingContinuously() {
    let rate = 1000
    var r = SilenceSegmentRotator(targetDuration: 5.0, graceDuration: 2.0, minSilenceDuration: 0.4,
                                  frameDuration: 0.05, sampleRate: rate)
    let speech = [Float](repeating: 0.2, count: 250)

    var segSamples = 0
    var splitOffset: Int?
    for _ in 0..<32 {
        if let s = r.checkSplit(speech[...], currentSegmentSamples: segSamples) {
            splitOffset = segSamples + s
            break
        }
        segSamples += speech.count
    }
    // target 5.0s + grace 2.0s = 7.0s (7000 samples) 处强制切段
    #expect(splitOffset == 7000)
}

@Test func silenceRotatorDisabledWhenTargetDurationIsZero() {
    let rate = 1000
    var r = SilenceSegmentRotator(targetDuration: 0, sampleRate: rate)
    #expect(!r.isEnabled)
    let quiet = [Float](repeating: 0.0, count: 1000)
    for i in 0..<10 {
        #expect(r.checkSplit(quiet[...], currentSegmentSamples: i * 1000) == nil)
    }
    #expect(!r.waitingForSilence)
}
