class AgentAndroid < Formula
  desc "Pure-Rust CLI & MCP server for physical Android automation over USB/Wireless ADB and scrcpy"
  homepage "https://github.com/minpeter/agent-android"
  version "0.10.12"
  license "AGPL-3.0-only"

  on_macos do
    on_arm do
      url "https://github.com/minpeter/agent-android/releases/download/v#{version}/agent-android-v#{version}-darwin-arm64.tar.gz"
      sha256 "REPLACE_WITH_DARWIN_ARM64_SHA256"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/minpeter/agent-android/releases/download/v#{version}/agent-android-v#{version}-linux-x86_64.tar.gz"
      sha256 "REPLACE_WITH_LINUX_X86_64_SHA256"
    end

    on_arm do
      url "https://github.com/minpeter/agent-android/releases/download/v#{version}/agent-android-v#{version}-linux-arm64.tar.gz"
      sha256 "REPLACE_WITH_LINUX_ARM64_SHA256"
    end
  end

  def install
    bin.install "agent-android"
    bin.install "agent-android-mcp"

    generate_completions_from_executable(bin/"agent-android", "completions")
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/agent-android --version")
  end
end
