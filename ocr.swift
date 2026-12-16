import Foundation
import Vision
import CoreImage

struct P: Decodable { let file: String; let thumb: String; let url: String; let type: String; let expect: String? }
let ps = try! JSONDecoder().decode([P].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))

func fetch(_ s: String) -> Data? {
    var req = URLRequest(url: URL(string: s)!)
    req.setValue("OCRProbe/1.0 (feasibility test)", forHTTPHeaderField: "User-Agent")
    let sem = DispatchSemaphore(value: 0)
    var out: Data?
    URLSession.shared.dataTask(with: req) { d, r, _ in
        if let h = r as? HTTPURLResponse, h.statusCode == 200 { out = d }
        sem.signal()
    }.resume()
    sem.wait()
    return out
}

// Join thousands separators between digits ("123 456", "123,456", "92.929"), then split into digit runs.
func digitRuns(_ s: String) -> [String] {
    let c = Array(s)
    var out = ""
    for (i, ch) in c.enumerated() {
        if " ,.'’".contains(ch), i > 0, i + 1 < c.count, c[i - 1].isNumber, c[i + 1].isNumber { continue }
        out.append(ch)
    }
    return out.split(whereSeparator: { !$0.isNumber }).map(String.init)
}

// Correct = same digits, or same digits plus one trailing tenths digit (mechanical tenths drum).
func matches(_ got0: String, _ exp: String) -> Bool {
    let got = String(got0.drop(while: { $0 == "0" }))
    return got == exp || (got.count == exp.count + 1 && got.hasPrefix(exp))
}

var stats: [String: (auto: Int, any: Int, n: Int)] = [:]
for (i, p) in ps.enumerated() {
    var d: Data? = nil
    for (k, u) in [p.thumb, p.thumb, p.url, p.url].enumerated() where d == nil {
        if k > 0 { Thread.sleep(forTimeInterval: 3) }
        d = fetch(u)
    }
    Thread.sleep(forTimeInterval: 1.5)
    guard let d, let img = CIImage(data: d) else {
        print("#\(i + 1) \(p.type) DOWNLOAD_FAIL \(p.file)")
        continue
    }
    var runs: [(String, Float)] = []
    var cropRuns: [String] = []
    for level in [VNRequestTextRecognitionLevel.accurate] {
        let r = VNRecognizeTextRequest()
        r.recognitionLevel = level
        r.usesLanguageCorrection = false
        try? VNImageRequestHandler(ciImage: img).perform([r])
        for o in r.results ?? [] {
            for cand in o.topCandidates(3) {
                for run in digitRuns(cand.string) { runs.append((run, cand.confidence)) }
            }
            // Framing proxy: crop this text box (+25% margin) and recognize again, like the in-app framing box.
            guard let top = o.topCandidates(1).first, digitRuns(top.string).contains(where: { $0.count >= 4 }) else { continue }
            let W = img.extent.width, H = img.extent.height, b = o.boundingBox
            let box = CGRect(x: (b.minX - b.width * 0.25) * W, y: (b.minY - b.height * 0.6) * H,
                             width: b.width * 1.5 * W, height: b.height * 2.2 * H).intersection(img.extent)
            let cr = VNRecognizeTextRequest()
            cr.recognitionLevel = .accurate
            cr.usesLanguageCorrection = false
            try? VNImageRequestHandler(ciImage: img.cropped(to: box)).perform([cr])
            for co in cr.results ?? [] {
                if let c1 = co.topCandidates(1).first { for run in digitRuns(c1.string) { cropRuns.append(run) } }
            }
        }
    }
    // Auto pick: longest run of 4-7 digits, ties broken by confidence.
    let pool = runs.filter { (4...7).contains($0.0.count) }
    let pick = pool.max { a, b in a.0.count != b.0.count ? a.0.count < b.0.count : a.1 < b.1 }?.0 ?? "-"
    let all = Array(Set(runs.map { $0.0 })).sorted { $0.count > $1.count }.prefix(14).joined(separator: " ")
    var verdict = "?"
    if let e = p.expect, !e.isEmpty {
        let ok = matches(pick, e)
        let any = runs.contains { matches($0.0, e) } || cropRuns.contains { matches($0, e) }
        verdict = ok ? "AUTO_OK" : (any ? "IN_LIST" : "MISS")
        var s = stats[p.type] ?? (0, 0, 0)
        s.n += 1
        if ok { s.auto += 1 }
        if any { s.any += 1 }
        stats[p.type] = s
    }
    print("#\(i + 1) \(p.type) expect=\(p.expect ?? "null") pick=\(pick) \(verdict) | \(all) || crop: \(Array(Set(cropRuns)).filter { $0.count >= 4 }.joined(separator: " "))")
}
for (k, s) in stats.sorted(by: { $0.key < $1.key }) {
    print("SUMMARY \(k): auto \(s.auto)/\(s.n), in-list \(s.any)/\(s.n)")
}
