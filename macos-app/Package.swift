// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MacLLMOp",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "MacLLMOpCore", targets: ["MacLLMOpCore"]),
        .executable(name: "MacLLMOpApp", targets: ["MacLLMOpApp"])
    ],
    targets: [
        .target(
            name: "MacLLMOpCore",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .executableTarget(
            name: "MacLLMOpApp",
            dependencies: ["MacLLMOpCore"],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "MacLLMOpTests",
            dependencies: ["MacLLMOpCore"],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
