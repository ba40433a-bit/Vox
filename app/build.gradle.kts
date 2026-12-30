import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

plugins {
  alias(libs.plugins.android.application)
}

android {
  namespace = "com.vox.assistant.ol"
  ndkVersion = "28.2.13676358"
  compileSdk { version = release(37) { minorApiLevel = 0 } }

  defaultConfig {
    applicationId = "com.vox.assistant.ol.ugyqpc"
    minSdk = 24
    targetSdk = 37
    versionCode = 1
    versionName = "1.0"

    ndk {
      abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
    }

    externalNativeBuild {
      cmake {
        cppFlags += listOf("-std=c++17")
      }
    }
  }

  val releaseKeystorePath = System.getenv("KEYSTORE_PATH") ?: "${rootDir}/my-upload-key.jks"
  val releaseStorePassword = System.getenv("STORE_PASSWORD")
  val releaseKeyPassword = System.getenv("KEY_PASSWORD")
  val hasReleaseSigning =
    file(releaseKeystorePath).exists() &&
      !releaseStorePassword.isNullOrBlank() &&
      !releaseKeyPassword.isNullOrBlank()

  signingConfigs {
    if (hasReleaseSigning) {
      create("release") {
        storeFile = file(releaseKeystorePath)
        storePassword = releaseStorePassword
        keyAlias = "upload"
        keyPassword = releaseKeyPassword
      }
    }
    create("debugConfig") {
      storeFile = file("${rootDir}/debug.keystore")
      storePassword = "android"
      keyAlias = "androiddebugkey"
      keyPassword = "android"
    }
  }

  buildTypes {
    release {
      isCrunchPngs = false
      isMinifyEnabled = false
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
      // Unsigned Release APK by default for external Termux signing; uses release signing only
      // when keystore file and passwords are explicitly supplied via environment variables.
      signingConfig = if (hasReleaseSigning) signingConfigs.getByName("release") else null
    }
    debug {
      // Do not remove or modify this signingConfig assignment. It is necessary for Android apps in
      // AI Studio.
      signingConfig = signingConfigs.getByName("debugConfig")
    }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_11
    targetCompatibility = JavaVersion.VERSION_11
  }

  buildFeatures {
    buildConfig = true
  }

  externalNativeBuild {
    cmake {
      path = file("src/main/cpp/CMakeLists.txt")
      version = "3.22.1"
    }
  }

  dependenciesInfo {
    includeInApk = false
    includeInBundle = true
  }

  androidResources {
    noCompress += listOf("bin")
  }
}

dependencies {
  testImplementation(libs.junit)
}

// Restore the pinned multilingual Whisper model when a source ZIP/Git checkout
// contains a missing, empty, or corrupted placeholder. The APK itself still
// bundles the verified model, so VOX speech recognition remains offline at runtime.
val whisperModelAsset = layout.projectDirectory.file("src/main/assets/models/ggml-base-q5_1.bin").asFile
val whisperModelExpectedSize = 59_707_625L
val whisperModelExpectedSha256 = "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"
val whisperModelPinnedUrl =
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/c521a4b02f422512d734391fdf08bb08c0862f68/ggml-base-q5_1.bin"

fun whisperModelSha256(file: File): String {
  val digest = MessageDigest.getInstance("SHA-256")
  file.inputStream().buffered().use { input ->
    val buffer = ByteArray(1024 * 1024)
    while (true) {
      val count = input.read(buffer)
      if (count < 0) break
      digest.update(buffer, 0, count)
    }
  }
  return digest.digest().joinToString("") { "%02x".format(it) }
}

fun isWhisperModelValid(file: File): Boolean =
  file.isFile && file.length() == whisperModelExpectedSize &&
    runCatching { whisperModelSha256(file) == whisperModelExpectedSha256 }.getOrDefault(false)

val ensureWhisperModel by tasks.registering {
  notCompatibleWithConfigurationCache("Restores Whisper model asset at execution time")
  outputs.file(whisperModelAsset)
  outputs.upToDateWhen { isWhisperModelValid(whisperModelAsset) }

  doLast {
    if (isWhisperModelValid(whisperModelAsset)) {
      logger.lifecycle("PASS: Bundled Whisper model already matches the pinned size and SHA-256.")
      return@doLast
    }

    val parent = whisperModelAsset.parentFile
    if (!parent.isDirectory && !parent.mkdirs()) {
      throw GradleException("Cannot create Whisper model asset directory: $parent")
    }
    val temporary = File(parent, whisperModelAsset.name + ".download")
    temporary.delete()
    var downloadFailure: Exception? = null
    for (attempt in 1..3) {
      val connection = (URL(whisperModelPinnedUrl).openConnection() as HttpURLConnection).apply {
        connectTimeout = 20_000
        readTimeout = 600_000
        instanceFollowRedirects = true
        setRequestProperty("User-Agent", "VOX-Android-Build/1.0")
      }
      try {
        connection.inputStream.use { input ->
          temporary.outputStream().buffered().use { output ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
              val count = input.read(buffer)
              if (count < 0) break
              output.write(buffer, 0, count)
            }
          }
        }
        downloadFailure = null
        break
      } catch (failure: Exception) {
        downloadFailure = failure
        temporary.delete()
        if (attempt < 3) Thread.sleep(2_000L * attempt)
      } finally {
        connection.disconnect()
      }
    }
    if (downloadFailure != null) {
      throw GradleException(
        "Unable to restore the pinned Whisper model after 3 attempts. Check network access to Hugging Face; no empty model will be packaged.",
        downloadFailure
      )
    }

    val actualSize = temporary.length()
    val actualSha256 = if (temporary.isFile) whisperModelSha256(temporary) else "missing"
    if (actualSize != whisperModelExpectedSize || actualSha256 != whisperModelExpectedSha256) {
      temporary.delete()
      throw GradleException(
        "Downloaded Whisper model failed verification: size=$actualSize, sha256=$actualSha256. Expected size=$whisperModelExpectedSize, sha256=$whisperModelExpectedSha256."
      )
    }

    try {
      Files.move(
        temporary.toPath(), whisperModelAsset.toPath(),
        StandardCopyOption.REPLACE_EXISTING,
        StandardCopyOption.ATOMIC_MOVE
      )
    } catch (_: AtomicMoveNotSupportedException) {
      Files.move(
        temporary.toPath(), whisperModelAsset.toPath(),
        StandardCopyOption.REPLACE_EXISTING
      )
    }
    logger.lifecycle("PASS: Restored and SHA-256 verified the pinned offline Whisper model asset.")
  }
}

// Unit tests read the real asset directly; Android packaging also needs it.
tasks.configureEach {
  if (name == "preBuild" || (name.startsWith("test") && name.endsWith("UnitTest"))) {
    dependsOn(ensureWhisperModel)
  }
}
