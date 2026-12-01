"""데이터셋 없이 실행하는 ViT 모델 구조·등가성·역전파 테스트."""
import unittest

import torch

from cv_models.vit import (
    MultiHeadSelfAttention,
    PatchEmbedding,
    TinyViT,
    TransformerEncoderBlock,
)


class TinyViTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_patch_embedding_shape_and_linear_equivalence(self):
        patch_embed = PatchEmbedding(image_size=32, patch_size=8, in_channels=3, embed_dim=64)
        images = torch.randn(2, 3, 32, 32)
        out = patch_embed(images)
        self.assertEqual(tuple(out.shape), (2, 16, 64))

        manual_patches = images.unfold(2, 8, 8).unfold(3, 8, 8)
        manual_patches = manual_patches.permute(0, 2, 3, 1, 4, 5).reshape(2, 16, -1)
        weight = patch_embed.proj.weight.reshape(64, -1)
        bias = patch_embed.proj.bias
        manual_out = manual_patches @ weight.T + bias
        torch.testing.assert_close(out, manual_out, atol=1e-5, rtol=1e-5)

    def test_attention_weights_row_sum(self):
        attn = MultiHeadSelfAttention(embed_dim=64, num_heads=4)
        x = torch.randn(2, 17, 64)
        out, weights = attn(x, return_attention=True)
        self.assertEqual(tuple(out.shape), (2, 17, 64))
        self.assertEqual(tuple(weights.shape), (2, 4, 17, 17))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 4, 17))

    def test_encoder_block_preserves_shape(self):
        block = TransformerEncoderBlock(embed_dim=64, num_heads=4, mlp_dim=128)
        x = torch.randn(2, 17, 64)
        out = block(x)
        self.assertEqual(tuple(out.shape), (2, 17, 64))

    def test_tiny_vit_forward_and_backward(self):
        model = TinyViT(image_size=32, patch_size=8, num_classes=10, embed_dim=64, depth=2, num_heads=4)
        images = torch.randn(2, 3, 32, 32, requires_grad=True)
        logits, attn_weights = model(images, return_attention=True)
        self.assertEqual(tuple(logits.shape), (2, 10))
        self.assertEqual(tuple(attn_weights.shape), (2, 4, 17, 17))

        logits.square().mean().backward()
        for grad in (
            images.grad,
            model.cls_token.grad,
            model.pos_embed.grad,
            model.patch_embed.proj.weight.grad,
        ):
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertGreater(grad.abs().max().item(), 0.0)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            PatchEmbedding(image_size=30, patch_size=8)
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(embed_dim=64, num_heads=5)
        with self.assertRaises(ValueError):
            TinyViT(depth=0)
        with self.assertRaises(ValueError):
            model = TinyViT(image_size=32, patch_size=8)
            model(torch.randn(1, 3, 28, 28))


if __name__ == '__main__':
    unittest.main()
