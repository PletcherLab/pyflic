"""An API key without its provider's library is said in words, not as an
import error.

pyFLIC declares neither ``anthropic`` nor ``openai`` as a dependency, so a
key in ``.env`` can name a provider whose library is not installed.  Each
provider then raises :class:`AISummaryError`, which the Hub already shows,
naming the library (as pySurvAnalysis's ``ProviderError`` does).
"""

from __future__ import annotations

import sys

import pytest

from pyflic.base.ai import AISummaryError, AnthropicSummarizer, OpenAISummarizer, SummaryPayload


@pytest.mark.parametrize("provider, library", [
    (AnthropicSummarizer, "anthropic"),
    (OpenAISummarizer, "openai"),
])
def test_a_key_without_its_library_says_which_library_is_missing(monkeypatch, provider, library):
    monkeypatch.setenv(provider.env_var, "sk-test-not-a-key")
    ## None in sys.modules makes the import fail, installed or not.
    monkeypatch.setitem(sys.modules, library, None)

    summarizer = provider()
    with pytest.raises(AISummaryError, match=f"`{library}`") as raised:
        summarizer.summarize(SummaryPayload(text="the report"), "instructions")
    assert provider.display_name in str(raised.value)
    assert isinstance(raised.value.__cause__, ImportError)

    with pytest.raises(AISummaryError, match=f"`{library}`"):
        provider.fetch_models()
