"""Offline tests for cache isolation and local configuration handling."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import llm
from engine import cache
from engine.types import WorkflowOutput


class CacheTests(unittest.TestCase):
    def test_cache_key_separates_lookback_and_llm_mode(self):
        base = cache._cache_key("600519.SH", lookback_days=365, enable_llm=False)
        longer = cache._cache_key("600519.SH", lookback_days=1095, enable_llm=False)
        llm_enabled = cache._cache_key("600519.SH", lookback_days=365, enable_llm=True)

        self.assertNotEqual(base, longer)
        self.assertNotEqual(base, llm_enabled)

    def test_cache_roundtrip_uses_matching_parameters(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.object(cache, "CACHE_DIR", Path(tmp_dir)):
                output = WorkflowOutput(ts_code="600519.SH", status="complete")

                cache.save_cache(
                    "600519.SH",
                    output,
                    lookback_days=365,
                    enable_llm=False,
                )

                cached = cache.get_cached(
                    "600519.SH",
                    lookback_days=365,
                    enable_llm=False,
                )
                mismatch = cache.get_cached(
                    "600519.SH",
                    lookback_days=1095,
                    enable_llm=False,
                )

                self.assertIsNotNone(cached)
                self.assertEqual(cached.ts_code, "600519.SH")
                self.assertIsNone(mismatch)

    def test_bad_cache_file_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.object(cache, "CACHE_DIR", Path(tmp_dir)):
                path = cache._cache_path("600519.SH", lookback_days=365)
                path.write_text("{bad json", encoding="utf-8")

                self.assertIsNone(cache.get_cached("600519.SH", lookback_days=365))


class LLMConfigTests(unittest.TestCase):
    def test_env_vars_override_saved_llm_config(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "llm_config.json"
            config_path.write_text(
                json.dumps({
                    "api_key": "from-file",
                    "base_url": "https://file.example",
                    "model": "file-model",
                    "max_tokens": 256,
                }),
                encoding="utf-8",
            )
            env = {
                "LLM_API_KEY": "from-env",
                "LLM_BASE_URL": "https://env.example",
                "LLM_MODEL": "env-model",
                "LLM_MAX_TOKENS": "1024",
            }

            with patch.object(llm, "CONFIG_PATH", config_path):
                with patch.dict(os.environ, env, clear=False):
                    config = llm.load_llm_config()

            self.assertEqual(config["api_key"], "from-env")
            self.assertEqual(config["base_url"], "https://env.example")
            self.assertEqual(config["model"], "env-model")
            self.assertEqual(config["max_tokens"], 1024)

    def test_save_llm_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "llm_config.json"
            saved = {
                "api_key": "secret",
                "base_url": "https://api.example",
                "model": "mimo-v2-pro",
                "max_tokens": 2048,
            }

            with patch.object(llm, "CONFIG_PATH", config_path):
                llm.save_llm_config(saved)
                loaded = llm.load_llm_config()

            self.assertEqual(loaded, saved)


if __name__ == "__main__":
    unittest.main()
