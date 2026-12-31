# 冻结权重

提取函数位于 `scripts/extract.py`。此目录只记录版本，不复制用户缓存中的权重。使用前先做一次离线试拍，脚本会核对所有原片的 SHA-256。

| 标识 | 调用与权重版本 | 输出 |
|---|---|---|
| resnet18 | [torchvision ResNet18_Weights.IMAGENET1K_V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)，resnet18-f37072fd.pth | avgpool 后 512 维 |
| dinov2 | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)，版本 ed25f3a31f01632728cabb09d1542f84ab7b0056 | CLS、有效块均值各 384 维，另存块向量与掩码 |
| clip | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)，版本 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 | CLIPVisionModelWithProjection.image_embeds，512 维 |

CLIP 的原始检查点同时含文本和视觉参数。仅取视觉编码器时，加载日志中未使用的 text_model、text_projection、logit_scale 属于预期。若报告视觉参数缺失或形状不符，应停止并核对版本。各次运行的实际张量哈希在数据集 cache 的同名 JSON 中。不同版本的张量键名也可能改变哈希。

ORB、SIFT 均使用 opencv-python 自带实现，无外部权重。
