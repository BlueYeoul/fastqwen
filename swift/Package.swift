// swift-tools-version:6.0
import PackageDescription

let package = Package(
  name: "FastQwen",
  platforms: [.macOS(.v15)],
  products: [
    .library(name: "FastQwenKit", targets: ["FastQwenKit"]),
    .executable(name: "fastqwen-swift", targets: ["fastqwen-swift"]),
  ],
  targets: [
    .target(
      name: "FastQwenKit",
      swiftSettings: [.unsafeFlags(["-Ounchecked", "-wmo"])]),
    .executableTarget(
      name: "fastqwen-swift",
      dependencies: ["FastQwenKit"],
      swiftSettings: [.unsafeFlags(["-Ounchecked", "-wmo"])]),
  ],
  swiftLanguageModes: [.v5]
)
