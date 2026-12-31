class Mcharness < Formula
  include Language::Python::Virtualenv

  desc "Zero-dependency five-wall isolation, host interception, and provenance harness for LLM evaluation"
  homepage "https://criticaldata.github.io/mcharness/"
  # After PyPI publishes v0.1.0, update url to PyPI sdist and sha256 to its exact digest.
  url "https://github.com/criticaldata/mcharness/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "REPLACE_WITH_PUBLISHED_SDIST_SHA256"
  license "MIT"

  depends_on "python@3.12"

  def install
    virtualenv_install_with_resources
  end

  test do
    assert_match "mcharness 0.1.0", shell_output("#{bin}/mcharness version")
    assert_match "subprocess", shell_output("#{bin}/mcharness list-backends")
  end
end
