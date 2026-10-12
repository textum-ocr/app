"""Real small CPU models verify dependency APIs without pretrained weights."""

import os
import sys
import tempfile
import unittest
import inspect

from PIL import Image
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (AutoProcessor, Kosmos2_5Config, Kosmos2_5ForConditionalGeneration,
                          RobertaTokenizerFast, TrOCRConfig, TrOCRProcessor, ViTConfig,
                          ViTImageProcessor, VisionEncoderDecoderConfig, VisionEncoderDecoderModel,
                          Qwen2_5_VLForConditionalGeneration)
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class ModelDependencyCompatibilityTests(unittest.TestCase):
    def test_model_and_download_api_imports(self):
        self.assertTrue(callable(AutoProcessor.from_pretrained))
        self.assertTrue(callable(Qwen2_5_VLForConditionalGeneration.from_pretrained))
        signature = inspect.signature(snapshot_download)
        for name in ("repo_id", "local_dir", "ignore_patterns", "local_files_only"):
            self.assertIn(name, signature.parameters)

    def test_trocr_processor_local_round_trip(self):
        vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "hello": 4}
        backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = RobertaTokenizerFast(tokenizer_object=backend, bos_token="<s>", pad_token="<pad>",
                                         eos_token="</s>", unk_token="<unk>")
        processor = TrOCRProcessor(ViTImageProcessor(size={"height": 16, "width": 16}), tokenizer)
        with tempfile.TemporaryDirectory(prefix="textum-tiny-processor-") as directory:
            processor.save_pretrained(directory)
            # The synthetic WordLevel tokenizer has no slow BPE vocab/merges.
            loaded = TrOCRProcessor.from_pretrained(directory, use_fast=True, local_files_only=True)
            with Image.new("RGB", (16, 16), "white") as image:
                pixels = loaded(images=image, return_tensors="pt").pixel_values
            self.assertEqual(tuple(pixels.shape), (1, 3, 16, 16))
            self.assertEqual(loaded.batch_decode([[4]], skip_special_tokens=True), ["hello"])

    def test_trocr_real_tiny_generation_and_local_loader_arguments(self):
        encoder = ViTConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=32, image_size=16, patch_size=8)
        decoder = TrOCRConfig(vocab_size=16, d_model=16, decoder_layers=1,
                              decoder_attention_heads=2, decoder_ffn_dim=32,
                              cross_attention_hidden_size=16, is_decoder=True, add_cross_attention=True)
        config = VisionEncoderDecoderConfig.from_encoder_decoder_configs(encoder, decoder)
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(prefix="textum-tiny-trocr-") as directory:
            torch.manual_seed(1)
            model = VisionEncoderDecoderModel(config).eval()
            model.save_pretrained(directory)
            loaded = VisionEncoderDecoderModel.from_pretrained(directory, dtype=torch.float32,
                                                               device_map="cpu", local_files_only=True).eval()
            with torch.inference_mode():
                result = loaded.generate(torch.zeros(1, 3, 16, 16), max_new_tokens=2,
                                         decoder_start_token_id=0, eos_token_id=2, pad_token_id=1)
            self.assertEqual(result.shape[0], 1)
            self.assertGreaterEqual(result.shape[1], 2)
            self.assertLessEqual(result.shape[1], 3)
            self.assertEqual(next(loaded.parameters()).device.type, "cpu")

    def test_kosmos_real_tiny_generation_local_reload_and_budget(self):
        config = Kosmos2_5Config(
            text_config={"vocab_size": 16, "embed_dim": 16, "layers": 1, "ffn_dim": 32,
                         "attention_heads": 2, "max_position_embeddings": 32},
            vision_config={"hidden_size": 16, "patch_embed_hidden_size": 12, "intermediate_size": 32,
                           "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 8,
                           "max_num_patches": 8}, latent_query_num=2)
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(prefix="textum-tiny-kosmos-") as directory:
            torch.manual_seed(1)
            model = Kosmos2_5ForConditionalGeneration(config).eval()
            model.save_pretrained(directory)
            loaded = Kosmos2_5ForConditionalGeneration.from_pretrained(directory, dtype=torch.float32,
                                                                     device_map="cpu", local_files_only=True).eval()
            input_ids = torch.tensor([[0, 4, 0, 0, 5, 6]])
            patches = torch.ones(1, 2, 14)  # row/column + twelve RGB patch values
            with torch.inference_mode():
                result = loaded.generate(input_ids=input_ids, flattened_patches=patches,
                    attention_mask=torch.ones_like(input_ids),
                    image_embeds_position_mask=torch.tensor([[0, 0, 1, 1, 0, 0]]),
                    max_new_tokens=2, eos_token_id=2, pad_token_id=1)
            self.assertEqual(result.shape[0], 1)
            self.assertGreaterEqual(result.shape[1], 7)
            self.assertLessEqual(result.shape[1], 8)
            from app.modules.kosmos import _kosmos_generation_budget
            self.assertEqual(_kosmos_generation_budget(loaded, input_ids), (6, 32, 25))


if __name__ == "__main__":
    unittest.main()
