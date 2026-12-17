// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Tola",
    products: [.library(name: "Tola", targets: ["Tola"])],
    targets: [
        .systemLibrary(name: "CTola", pkgConfig: "tola"),
        .target(name: "Tola", dependencies: ["CTola"])
    ]
)
