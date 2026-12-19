plugins {
    kotlin("jvm") version "2.2.20"
}
group = "studio.nodoka"
version = "0.8.1"

repositories { mavenCentral() }

dependencies { implementation("net.java.dev.jna:jna:5.17.0") }

java {
    sourceCompatibility = JavaVersion.VERSION_1_8
    targetCompatibility = JavaVersion.VERSION_1_8
}
kotlin.compilerOptions.jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_1_8)
