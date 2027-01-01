// Cuts the person out of every picture with Apple's own Vision framework. Nothing is downloaded and nothing leaves the computer.
// In (standard input): raw BGRA pictures of <width> x <height>. Out, for every picture: width and height as Int32, then one byte per point.
import CoreVideo
import Foundation
import Vision

let arguments = CommandLine.arguments
guard arguments.count == 3, let width = Int(arguments[1]), let height = Int(arguments[2]) else {
    FileHandle.standardError.write("usage: cutout <width> <height>\n".data(using: .utf8)!)
    exit(2)
}
let input = FileHandle.standardInput, output = FileHandle.standardOutput, size = width * height * 4
let request = VNGeneratePersonSegmentationRequest()
request.qualityLevel = .accurate
request.outputPixelFormat = kCVPixelFormatType_OneComponent8
let handler = VNSequenceRequestHandler()

func read(_ count: Int) -> Data? {
    var data = Data(capacity: count)
    while data.count < count {
        guard let more = try? input.read(upToCount: count - data.count), !more.isEmpty else { return nil }
        data.append(more)
    }
    return data
}

var buffer: CVPixelBuffer?
CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
guard let picture = buffer else { exit(3) }

while let data = read(size) {
    autoreleasepool {
        CVPixelBufferLockBaseAddress(picture, [])
        let row = CVPixelBufferGetBytesPerRow(picture), base = CVPixelBufferGetBaseAddress(picture)!
        data.withUnsafeBytes { source in
            for y in 0..<height { memcpy(base + y * row, source.baseAddress! + y * width * 4, width * 4) }
        }
        CVPixelBufferUnlockBaseAddress(picture, [])
        do { try handler.perform([request], on: picture) } catch {
            FileHandle.standardError.write("\(error)\n".data(using: .utf8)!)
            exit(4)
        }
        guard let mask = request.results?.first?.pixelBuffer else { exit(5) }
        CVPixelBufferLockBaseAddress(mask, .readOnly)
        let w = CVPixelBufferGetWidth(mask), h = CVPixelBufferGetHeight(mask), step = CVPixelBufferGetBytesPerRow(mask)
        var out = Data(capacity: 8 + w * h)
        withUnsafeBytes(of: Int32(w).littleEndian) { out.append(contentsOf: $0) }
        withUnsafeBytes(of: Int32(h).littleEndian) { out.append(contentsOf: $0) }
        let first = CVPixelBufferGetBaseAddress(mask)!
        for y in 0..<h { out.append(Data(bytes: first + y * step, count: w)) }
        CVPixelBufferUnlockBaseAddress(mask, .readOnly)
        output.write(out)
    }
}
