# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Block modules."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock

__all__ = (
    "C1",
    "C2",
    "C2PSA",
    "C3",
    "C3TR",
    "CIB",
    "DFL",
    "ELAN1",
    "IR_AFAB",
    "PSA",
    "SFEM",
    "SPP",
    "SPPELAN",
    "SPPF",
    "AConv",
    "ADown",
    "Attention",
    "BNContrastiveHead",
    "Bottleneck",
    "BottleneckCSP",
    "C2f",
    "C2fAttn",
    "C2fCIB",
    "C2fPSA",
    "C3Ghost",
    "C3k2",
    "C3x",
    "CBFuse",
    "CBLinear",
    "CIFusion",
    "ContrastiveHead",
    "DiffGatedFusion",
    "IRRefineFusion",
    "SRReconGate",
    "DySample",
    "WeightedFusionConcat",
    "GatedFusion",
    "GhostBottleneck",
    "HGBlock",
    "HGStem",
    "ImagePoolingAttn",
    "ModalityDropout",
    "ModalSlice",
    "ReliabilityConcat",
    "SensorCorruption",
    "Proto",
    "RepC3",
    "RepNCSPELAN4",
    "RepVGGDW",
    "ResNetLayer",
    "SCDown",
    "TorchVision",
)


class DFL(nn.Module):
    """Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://arxiv.org/abs/2006.04388
    """

    def __init__(self, c1: int = 16):
        """Initialize the DFL module with a fixed, non-trainable integral convolution.

        Args:
            c1 (int): Number of distribution bins per box side (reg_max).
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode distributions of shape (B, 4 * c1, A) into expected box distances of shape (B, 4, A)."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """Ultralytics YOLO models mask Proto module for segmentation models."""

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            c1 (int): Input channels.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate prototype masks from the input feature map, upsampled 2x, with shape (B, c2, 2H, 2W)."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1: int, cm: int, c2: int):
        """Initialize the StemBlock of PPHGNetV2.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(
        self,
        c1: int,
        cm: int,
        c2: int,
        k: int = 3,
        n: int = 6,
        lightconv: bool = False,
        shortcut: bool = False,
        act: nn.Module | None = None,
    ):
        """Initialize HGBlock with specified parameters.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of LightConv or Conv blocks.
            lightconv (bool): Whether to use LightConv.
            shortcut (bool): Whether to use shortcut connection.
            act (nn.Module, optional): Activation function. Defaults to nn.ReLU() if None.
        """
        super().__init__()
        act = nn.ReLU() if act is None else act
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1: int, c2: int, k: tuple[int, ...] = (5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (tuple): Kernel sizes for max pooling.
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    export = False

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize the SPPF layer with given input/output channels and kernel size.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of pooling iterations.
            shortcut (bool): Whether to use shortcut connection.

        Notes:
            With the default k=5 and n=3, this module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sequential pooling operations to input and return concatenated feature maps."""
        y = [self.cv1(x)]
        k = self.m.kernel_size
        # Faster on CPU only, CUDA and exports keep square pooling; export first so torch.fx tracing never reads device
        separable = not self.export and x.device.type == "cpu"
        for _ in range(getattr(self, "n", 3)):
            # Pool width first to preserve square pooling's row-major tie breaking during backpropagation.
            y.append(
                F.max_pool2d(F.max_pool2d(y[-1], (1, k), 1, (0, k // 2)), (k, 1), 1, (k // 2, 0))
                if separable
                else self.m(y[-1])
            )
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        """Initialize the CSP Bottleneck with 1 convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of convolutions.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and residual connection to input tensor."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize a CSP Bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize a CSP bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize the CSP Bottleneck with 3 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 3 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with cross-convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 1.0):
        """Initialize RepC3 module with RepConv blocks.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepConv blocks.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of RepC3 module."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with TransformerBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Transformer blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with GhostBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Ghost bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/Efficient-AI-Backbones."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        """Initialize Ghost Bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply skip connection and addition to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple = (3, 3), e: float = 0.5):
        """Initialize a standard bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes of cv1 and cv2, each an int or an (h, w) tuple.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck with optional shortcut connection."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize CSP Bottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CSP bottleneck with 4 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1: int, c2: int, s: int = 1, e: int = 4):
        """Initialize ResNet block.

        Args:
            c1 (int): Input channels.
            c2 (int): Bottleneck channels. The block outputs e * c2 channels.
            s (int): Stride.
            e (int): Expansion ratio.
        """
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1: int, c2: int, s: int = 1, is_first: bool = False, n: int = 1, e: int = 4):
        """Initialize ResNet layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels if `is_first`, otherwise bottleneck channels (the layer outputs e * c2 channels).
            s (int): Stride.
            is_first (bool): Whether this is the first layer.
            n (int): Number of ResNet blocks.
            e (int): Expansion ratio.
        """
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block."""

    def __init__(self, c1: int, c2: int, nh: int = 1, ec: int = 128, gc: int = 512, scale: bool = False):
        """Initialize MaxSigmoidAttnBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            nh (int): Number of heads.
            ec (int): Embedding channels.
            gc (int): Guide channels.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None
        self.gl = nn.Linear(gc, ec)
        self.bias = nn.Parameter(torch.zeros(nh))
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False)
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass of MaxSigmoidAttnBlock.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor.

        Returns:
            (torch.Tensor): Output tensor after attention.
        """
        bs, _, h, w = x.shape

        guide = self.gl(guide)
        guide = guide.view(bs, guide.shape[1], self.nh, self.hc)
        embed = self.ec(x) if self.ec is not None else x
        embed = embed.view(bs, self.nh, self.hc, h, w)

        aw = (embed.flatten(3).transpose(2, 3) @ guide.permute(0, 2, 3, 1)).max(dim=-1)[0].view(bs, self.nh, h, w)
        aw = aw / (self.hc**0.5)
        aw = aw + self.bias[None, :, None, None]
        aw = aw.sigmoid() * self.scale

        x = self.proj_conv(x)
        x = x.view(bs, self.nh, -1, h, w)
        x = x * aw.unsqueeze(2)
        return x.view(bs, -1, h, w)


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        ec: int = 128,
        nh: int = 1,
        gc: int = 512,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ):
        """Initialize C2f module with attention mechanism.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            ec (int): Embedding channels for attention.
            nh (int): Number of heads for attention.
            gc (int): Guide channels for attention.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer with attention.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk().

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information."""

    def __init__(
        self, ec: int = 256, ch: tuple[int, ...] = (), ct: int = 512, nh: int = 8, k: int = 3, scale: bool = False
    ):
        """Initialize ImagePoolingAttn module.

        Args:
            ec (int): Embedding channels.
            ch (tuple): Channel dimensions for feature maps.
            ct (int): Channel dimension for text embeddings.
            nh (int): Number of attention heads.
            k (int): Kernel size for pooling.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec))
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x: list[torch.Tensor], text: torch.Tensor) -> torch.Tensor:
        """Forward pass of ImagePoolingAttn.

        Args:
            x (list[torch.Tensor]): List of input feature maps.
            text (torch.Tensor): Text embeddings.

        Returns:
            (torch.Tensor): Enhanced text embeddings.
        """
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models."""

    def __init__(self):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        x = (w @ x.flatten(2)).view(-1, w.shape[1], *x.shape[2:])
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """Batch Norm Contrastive Head using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    """

    def __init__(self, embed_dims: int):
        """Initialize BNContrastiveHead.

        Args:
            embed_dims (int): Embedding dimensions for features.
        """
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def fuse(self):
        """Fuse the batch normalization layer in the BNContrastiveHead module."""
        del self.norm
        del self.bias
        del self.logit_scale
        self.forward = self.forward_fuse

    @staticmethod
    def forward_fuse(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Pass image features through unchanged after fusing."""
        return x

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning with batch normalization.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)

        x = (w @ x.flatten(2)).view(-1, w.shape[1], *x.shape[2:])
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple = (3, 3), e: float = 0.5):
        """Initialize RepBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes of cv1 and cv2, each an int or an (h, w) tuple.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize RepCSP layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepBottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int, n: int = 1):
        """Initialize CSP-ELAN layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for RepCSP.
            n (int): Number of RepCSP blocks.
        """
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int):
        """Initialize ELAN1 layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for convolutions.
        """
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv."""

    def __init__(self, c1: int, c2: int):
        """Initialize AConv module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1: int, c2: int):
        """Initialize ADown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, k: int = 5):
        """Initialize SPP-ELAN block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            k (int): Kernel size for max pooling.
        """
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1: int, c2s: list[int], k: int = 1, s: int = 1, p: int | None = None, g: int = 1):
        """Initialize CBLinear module.

        Args:
            c1 (int): Input channels.
            c2s (list[int]): List of output channel sizes.
            k (int): Kernel size.
            s (int): Stride.
            p (int | None): Padding.
            g (int): Groups.
        """
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx: list[int]):
        """Initialize CBFuse module.

        Args:
            idx (list[int]): Indices for feature selection.
        """
        super().__init__()
        self.idx = idx

    def forward(self, xs: list[tuple[torch.Tensor, ...] | torch.Tensor]) -> torch.Tensor:
        """Forward pass through CBFuse layer.

        Args:
            xs (list[tuple[torch.Tensor, ...] | torch.Tensor]): CBLinear output tuples, each indexed by `idx`, followed
                by the target feature map whose spatial size they are resized to.

        Returns:
            (torch.Tensor): Fused output tensor.
        """
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class C3f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize CSP bottleneck layer with three convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv((2 + n) * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C3f layer."""
        y = [self.cv2(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv3(torch.cat(y, 1))


class C3k2(C2f):
    """C2f variant whose inner blocks are Bottleneck, C3k, or Bottleneck + PSABlock attention modules."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize C3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            attn (bool): Whether to use attention blocks.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        """Initialize C3k module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth-wise convolutional block in RepVGG architecture."""

    def __init__(self, ed: int) -> None:
        """Initialize RepVGGDW module.

        Args:
            ed (int): Input and output channels.
        """
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth-wise convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the fused RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth-wise convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """Fuse the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        if not hasattr(self, "conv1"):
            return  # already fused
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """Compact Inverted Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5, lk: bool = False):
        """Initialize the CIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            e (float): Expansion ratio.
            lk (bool): Whether to use RepVGGDW.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use large kernel. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for hidden channels. Defaults to 0.5.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, lk: bool = False, g: int = 1, e: float = 0.5
    ):
        """Initialize C2fCIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of CIB modules.
            shortcut (bool): Whether to use shortcut connection.
            lk (bool): Whether to use large kernel.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
        format (str | None): Export format set at export time; "coreml" uses `F.scaled_dot_product_attention`.
    """

    format = None

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        """Initialize multi-head attention module.

        Args:
            dim (int): Input dimension.
            num_heads (int): Number of attention heads.
            attn_ratio (float): Attention ratio for key dimension.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        if self.format == "coreml" and hasattr(F, "scaled_dot_product_attention"):
            x = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
            x = x.transpose(-2, -1).reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        else:
            attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
            x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True) -> None:
        """Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c1.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1: int, c2: int, e: float = 0.5):
        """Initialize PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass in PSA module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c1.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2fPSA(C2f):
    """C2fPSA module with enhanced feature extraction using PSA blocks.

    This class extends the C2f module by incorporating PSA blocks for improved attention mechanisms and feature
    extraction.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c2.
        m (nn.ModuleList): List of PSABlock modules for feature extraction.

    Methods:
        forward: Performs a forward pass through the C2fPSA module.
        forward_split: Performs a forward pass using split() instead of chunk().

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules.block import C2fPSA
        >>> model = C2fPSA(c1=64, c2=64, n=3, e=0.5)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2fPSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        assert c1 == c2
        super().__init__(c1, c2, n=n, e=e)
        self.m = nn.ModuleList(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n))


class SCDown(nn.Module):
    """SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules.block import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1: int, c2: int, k: int, s: int):
        """Initialize SCDown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and downsampling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Downsampled output tensor.
        """
        return self.cv2(self.cv1(x))


class TorchVision(nn.Module):
    """TorchVision module to allow loading any torchvision model.

    This class provides a way to load a model from the torchvision library, optionally load pre-trained weights, and
    customize the model by truncating or unwrapping layers.

    Args:
        model (str): Name of the torchvision model to load.
        weights (str, optional): Pre-trained weights to load. Default is "DEFAULT".
        unwrap (bool, optional): Unwrap the model to a sequential containing all but the last `truncate` layers. Default
            is True.
        truncate (int, optional): Number of layers to truncate from the end if `unwrap` is True. Default is 2.
        split (bool, optional): Return the input and the outputs of all child modules as a list if `unwrap` is True.
            Default is False.

    Attributes:
        m (nn.Module): The loaded torchvision model, possibly truncated and unwrapped.
    """

    def __init__(
        self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 2, split: bool = False
    ):
        """Load the model and weights from torchvision.

        Args:
            model (str): Name of the torchvision model to load.
            weights (str): Pre-trained weights to load.
            unwrap (bool): Whether to unwrap the model.
            truncate (int): Number of layers to truncate.
            split (bool): Whether to split the output.
        """
        import torchvision  # scope for faster 'import ultralytics'

        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = list(self.m.children())
            if isinstance(layers[0], nn.Sequential):  # Second-level for some models like EfficientNet, Swin
                layers = [*list(layers[0].children()), *layers[1:]]
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
            self.split = split
        else:
            self.split = False
            self.m.head = self.m.heads = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor | list[torch.Tensor]): Output tensor, or if `split` is True, a list containing the input
                followed by the output of each child module.
        """
        if self.split:
            y = [x]
            y.extend(m(y[-1]) for m in self.m)
        else:
            y = self.m(x)
        return y


class AAttn(nn.Module):
    """Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided into.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, area: int = 1):
        """Initialize an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.all_head_dim = all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, all_head_dim, 7, 1, 3, g=all_head_dim, act=False)

    def __setstate__(self, state):
        """Add missing all_head_dim attribute to old checkpoints."""
        super().__setstate__(state)
        if not hasattr(self, "all_head_dim"):
            self.all_head_dim = self.head_dim * self.num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through the area-attention.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention.
        """
        B, _, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, self.all_head_dim * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q * (self.head_dim**-0.5)).transpose(-2, -1) @ k
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, self.all_head_dim)
            v = v.reshape(B // self.area, N * self.area, self.all_head_dim)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, self.all_head_dim).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, self.all_head_dim).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 1.2, area: int = 1):
        """Initialize an Area-attention block module.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        """Initialize weights using a truncated normal distribution.

        Args:
            m (nn.Module): Module to initialize.
        """
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention and feed-forward processing.
        """
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f(nn.Module):
    """Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize Area-Attention C2f module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided into.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock must be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through A2C2f layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network for transformer-based architectures."""

    def __init__(self, gc: int, ec: int, e: int = 4) -> None:
        """Initialize SwiGLU FFN with input dimension, output dimension, and expansion factor.

        Args:
            gc (int): Guide channels.
            ec (int): Embedding channels.
            e (int): Expansion factor.
        """
        super().__init__()
        self.w12 = nn.Linear(gc, e * ec)
        self.w3 = nn.Linear(e * ec // 2, ec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU transformation to input features."""
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


class Residual(nn.Module):
    """Residual connection wrapper for neural network modules."""

    def __init__(self, m: nn.Module) -> None:
        """Initialize residual module with the wrapped module.

        Args:
            m (nn.Module): Module to wrap with residual connection.
        """
        super().__init__()
        self.m = m
        nn.init.zeros_(self.m.w3.bias)
        # For models with l scale, please change the initialization to
        # nn.init.constant_(self.m.w3.weight, 1e-6)
        nn.init.zeros_(self.m.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual connection to input features."""
        return x + self.m(x)


class SAVPE(nn.Module):
    """Spatial-Aware Visual Prompt Embedding module for feature enhancement."""

    def __init__(self, ch: list[int], c3: int, embed: int):
        """Initialize SAVPE module with channels, intermediate channels, and embedding dimension.

        Args:
            ch (list[int]): List of input channel dimensions.
            c3 (int): Intermediate channels.
            embed (int): Embedding dimension.
        """
        super().__init__()
        self.cv1 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3), Conv(c3, c3, 3), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity()
            )
            for i, x in enumerate(ch)
        )

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 1), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity())
            for i, x in enumerate(ch)
        )

        self.c = 16
        self.cv3 = nn.Conv2d(3 * c3, embed, 1)
        self.cv4 = nn.Conv2d(3 * c3, self.c, 3, padding=1)
        self.cv5 = nn.Conv2d(1, self.c, 3, padding=1)
        self.cv6 = nn.Sequential(Conv(2 * self.c, self.c, 3), nn.Conv2d(self.c, self.c, 3, padding=1))

    def forward(self, x: list[torch.Tensor], vp: torch.Tensor) -> torch.Tensor:
        """Process input features and visual prompts to generate visual prompt embeddings.

        Args:
            x (list[torch.Tensor]): Multi-scale feature maps from the neck.
            vp (torch.Tensor): Visual prompt masks with shape (B, Q, H, W), matching the first feature map's spatial
                size.

        Returns:
            (torch.Tensor): L2-normalized prompt embeddings with shape (B, Q, embed).
        """
        y = [self.cv2[i](xi) for i, xi in enumerate(x)]
        y = self.cv4(torch.cat(y, dim=1))

        x = [self.cv1[i](xi) for i, xi in enumerate(x)]
        x = self.cv3(torch.cat(x, dim=1))

        B, C, H, W = x.shape

        Q = vp.shape[1]

        x = x.view(B, C, -1)

        y = y.reshape(B, 1, self.c, H, W).expand(-1, Q, -1, -1, -1).reshape(B * Q, self.c, H, W)
        vp = vp.reshape(B, Q, 1, H, W).reshape(B * Q, 1, H, W)

        y = self.cv6(torch.cat((y, self.cv5(vp)), dim=1))

        y = y.reshape(B, Q, self.c, -1)
        vp = vp.reshape(B, Q, 1, -1)

        score = y * vp + torch.logical_not(vp) * torch.finfo(y.dtype).min
        score = F.softmax(score, dim=-1).to(y.dtype)
        aggregated = score.transpose(-2, -3) @ x.reshape(B, self.c, C // self.c, -1).transpose(-1, -2)

        return F.normalize(aggregated.transpose(-2, -3).reshape(B, Q, -1), dim=-1, p=2)


class Proto26(Proto):
    """Ultralytics YOLO26 models mask Proto module for segmentation models."""

    def __init__(self, ch: tuple = (), c_: int = 256, c2: int = 32, nc: int = 80):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            ch (tuple): Tuple of channel sizes from backbone feature maps.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
            nc (int): Number of classes for semantic segmentation.
        """
        super().__init__(c_, c_, c2)
        self.feat_refine = nn.ModuleList(Conv(x, ch[0], k=1) for x in ch[1:])
        self.feat_fuse = Conv(ch[0], c_, k=3)
        self.semseg = nn.Sequential(Conv(ch[0], c_, k=3), Conv(c_, c_, k=3), nn.Conv2d(c_, nc, 1))

    def forward(
        self, x: list[torch.Tensor], return_semantic: bool = True
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Perform a forward pass by fusing multi-scale feature maps and generating proto masks.

        Args:
            x (list[torch.Tensor]): Multi-scale feature maps, highest resolution first.
            return_semantic (bool): Whether to also return semantic segmentation logits during training.

        Returns:
            (torch.Tensor | tuple[torch.Tensor, torch.Tensor]): Prototype masks, or a tuple of (prototype masks,
                semantic logits) when training with `return_semantic` True.
        """
        feat = x[0]
        for i, f in enumerate(self.feat_refine):
            up_feat = f(x[i + 1])
            # Constant scale (P4/P5 -> P3) keeps the upsample static for dynamic-shape CoreML export
            up_feat = F.interpolate(up_feat, scale_factor=2 ** (i + 1), mode="nearest")
            feat = feat + up_feat
        p = super().forward(self.feat_fuse(feat))
        if self.training and return_semantic:
            semantic = self.semseg(feat)
            return (p, semantic)
        return p

    def fuse(self):
        """Fuse the model for inference by removing the semantic segmentation head."""
        self.semseg = None


class RealNVP(nn.Module):
    """RealNVP: a flow-based generative model.

    References:
        https://arxiv.org/abs/1605.08803
        https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/utils/realnvp.py
    """

    @staticmethod
    def nets():
        """Get the scale model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh())

    @staticmethod
    def nett():
        """Get the translation model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    def __init__(self):
        """Initialize RealNVP with 6 alternating-mask coupling layers."""
        super().__init__()

        # loc/cov are no longer read (the prior is the closed-form standard normal in log_prob) but stay registered so
        # checkpoints saved before 8.4.126 still resume: the EMA state is loaded strictly.
        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))

        self.s = torch.nn.ModuleList([self.nets() for _ in range(len(self.mask))])
        self.t = torch.nn.ModuleList([self.nett() for _ in range(len(self.mask))])
        self.init_weights()

    def init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def backward_p(self, x):
        """Map data-space samples to the latent space and compute the log-determinant of the Jacobian.

        Args:
            x (torch.Tensor): Samples in data space with shape (N, 2).

        Returns:
            z (torch.Tensor): Latent samples with shape (N, 2).
            log_det_jacob (torch.Tensor): Log-determinant of the Jacobian with shape (N,).
        """
        log_det_jacob, z = x.new_zeros(x.shape[0]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_jacob -= s.sum(dim=1)
        return z, log_det_jacob

    def log_prob(self, x):
        """Calculate the log probability of given samples in data space.

        Args:
            x (torch.Tensor): Samples in data space with shape (N, 2).

        Returns:
            (torch.Tensor): Log probabilities with shape (N,).
        """
        if x.dtype == torch.float32 and self.s[0][0].weight.dtype != torch.float32:
            self.float()
        z, log_det = self.backward_p(x)
        # Closed-form log N(z; 0, I) in 2-D; fp32 keeps z**2 from overflowing under AMP.
        return -0.5 * (z.float() ** 2).sum(-1) - math.log(2 * math.pi) + log_det


def _drop_modality(x: torch.Tensor, p: float) -> torch.Tensor:
    """Zero either half of a paired tensor with mutually exclusive probabilities p/2."""
    r = torch.rand(x.shape[0], 1, 1, 1, device=x.device)
    rgb, ir = x.chunk(2, 1)
    return torch.cat((rgb * (r >= p / 2), ir * ((r < p / 2) | (r >= p))), 1)


class ModalityDropout(nn.Module):
    """Randomly remove one sensor before the two encoders during training."""

    def __init__(self, p: float):
        """Set the total probability of dropping one of the two input streams."""
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return paired images with both streams intact during inference."""
        return _drop_modality(x, self.p) if self.training else x


class SensorCorruption(nn.Module):
    """Train with mutually exclusive outages, local occlusion, low contrast and infrared displacement."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Corrupt one sensor in each selected training pair, preserving visible-frame labels."""
        if not self.training:
            return x
        b, _, h, w = x.shape
        event = torch.randint(20, (b, 1, 1, 1), device=x.device)
        cx, cy = torch.rand(2, b, 1, 1, 1, device=x.device) * 0.6 + 0.2
        patch = ((torch.arange(w, device=x.device) / w - cx).abs() < 0.2) & (
            (torch.arange(h, device=x.device)[:, None] / h - cy).abs() < 0.2
        )
        rgb, ir = x.chunk(2, 1)
        streams = []
        for i, stream in enumerate((rgb, ir)):
            missing = (event == i) | ((event == i + 2) & patch)
            low = (stream - 0.5) * 0.25 + 0.5
            streams.append(torch.where(event == i + 4, low, stream).masked_fill(missing, 0))
        for code, dx in ((6, 4), (7, -4), (8, 12), (9, -12)):
            streams[1] = torch.where(event == code, F.pad(ir, (dx, -dx)), streams[1])
        return torch.cat(streams, 1)


class ReliabilityConcat(nn.Module):
    """Suppress zero-filled sensors and optionally learn local weights for the two stride-eight streams."""

    def __init__(self, learned: bool = True):
        """Initialize the local modulation at unity so both variants start with the same masking rule."""
        super().__init__()
        self.score = None
        if learned:
            # Preserve the initialization of downstream layers in the matched control.
            with torch.random.fork_rng(devices=[]):
                self.score = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 2, 1))
            nn.init.zeros_(self.score[-1].weight)
            nn.init.zeros_(self.score[-1].bias)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Use local image statistics and encoder responses to modulate each stream before differencing."""
        rgb, ir, image = x
        intensity = image.float().reshape(image.shape[0], 2, 3, *image.shape[-2:]).mean(2)
        mean = F.avg_pool2d(intensity, 8)
        scale = (mean.amax((2, 3), keepdim=True) > 0).to(rgb.dtype)
        if self.score is not None:
            variance = (F.avg_pool2d(intensity.square(), 8) - mean.square()).clamp_min(0)
            response = torch.cat([f.abs().mean(1, keepdim=True) for f in (rgb, ir)], 1)
            desc = torch.cat((mean, variance, response), 1).to(rgb.dtype)
            scale = scale * (2 * self.score(desc).sigmoid())
        return torch.cat((rgb * scale[:, :1], ir * scale[:, 1:]), 1)


class ModalSlice(nn.Module):
    """Select one modality half of a concatenated two-modality tensor.

    An RGB-IR detector is fed a single tensor holding [RGB, IR]. This layer routes one modality into its own stream, so
    both streams stay pixel-aligned by construction instead of relying on a second dataloader, and stays valid for both
    the 6-channel model input and the fused 2c feature maps between the two streams.

    Attributes:
        half (int): 0 selects the RGB half, 1 selects the IR half.

    Examples:
        >>> ModalSlice(1)(torch.zeros(1, 6, 64, 64)).shape
        torch.Size([1, 3, 64, 64])
    """

    def __init__(self, half: int = 0):
        """Initialize the half selector.

        Args:
            half (int): 0 selects the RGB half, 1 selects the IR half.
        """
        super().__init__()
        self.half = half

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the RGB half when ``half`` is 0, otherwise the IR half."""
        c = x.shape[1] // 2
        return x[:, self.half * c : (self.half + 1) * c]

    def __repr__(self) -> str:
        """Return a readable representation including the selected half."""
        return f"{self.__class__.__name__}(half={self.half})"


class CIFusion(nn.Module):
    """Cross-modal channel-interaction fusion for concatenated RGB+IR features.

    The two modalities are concatenated to 2c channels and re-weighted by a shared squeeze-excitation gate. The gated
    response of each modality is then added to the partner modality, so every output channel carries both its own
    gated response and the cross-modal response. Input and output both keep 2c channels.

    Attributes:
        c (int): Channels of a single modality.

    Examples:
        >>> m = CIFusion(64)
        >>> m(torch.zeros(1, 128, 80, 80)).shape
        torch.Size([1, 128, 80, 80])
    """

    def __init__(self, c1: int, r: int = 16):
        """Initialize the fusion gate.

        Args:
            c1 (int): Channels of a single modality, i.e. half of the concatenated input channels.
            r (int): Squeeze-excitation reduction ratio.
        """
        super().__init__()
        self.c = c1
        c_ = max(2 * c1 // r, 8)
        self.fc = nn.Sequential(
            nn.Linear(2 * c1, c_, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_, 2 * c1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse concatenated [RGB, IR] features of shape (B, 2c, H, W)."""
        b, c = x.shape[:2]
        y = x * self.fc(x.mean((2, 3))).view(b, c, 1, 1)  # channel-gated response of both modalities
        return x + torch.cat((y[:, self.c :], y[:, : self.c]), 1)  # add each gated response to the partner modality

    def __repr__(self) -> str:
        """Return a readable representation including the single-modality channels."""
        return f"{self.__class__.__name__}(c1={self.c})"


class GatedFusion(nn.Module):
    """Gated RGB-IR fusion that merges two aligned feature maps into one stream.

    A per-pixel, per-channel sigmoid gate predicts the RGB weight from the concatenated ``[RGB, IR]`` features; the IR
    weight is its complement, so the dominant modality is enhanced and the weaker one suppressed. The gate bias starts at
    zero (weight 0.5), keeping both modalities symmetric at initialization. The fusion projection is a standard ``Conv``
    (Conv1x1 + BN + SiLU) so ``model.fuse()`` folds its BatchNorm into the convolution. Gate statistics are no longer
    computed inside ``forward`` (which caused a device sync every step); call :meth:`gate_stats` explicitly when needed.

    Attributes:
        c (int): Channels of a single modality.

    Examples:
        >>> m = GatedFusion(64)
        >>> m(torch.zeros(1, 128, 80, 80)).shape
        torch.Size([1, 64, 80, 80])
    """

    def __init__(self, c1: int):
        """Initialize the modality gate and fusion projection.

        Args:
            c1 (int): Channels of a single modality, i.e. half of the concatenated input channels.
        """
        super().__init__()
        self.c = c1
        self.gate = nn.Conv2d(2 * c1, c1, 1)  # sigmoid -> RGB weight, (1 - w) -> IR weight
        nn.init.zeros_(self.gate.bias)  # w starts at ~0.5 for both modalities
        self.proj = Conv(c1, c1, 1)  # Conv1x1 + BN + SiLU; BN folds into conv during model.fuse()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Remap legacy ``proj.0.* / proj.1.*`` keys from the old Sequential(Conv2d, BN, SiLU) layout."""
        legacy = {
            f"{prefix}proj.0.weight": f"{prefix}proj.conv.weight",
            f"{prefix}proj.1.weight": f"{prefix}proj.bn.weight",
            f"{prefix}proj.1.bias": f"{prefix}proj.bn.bias",
            f"{prefix}proj.1.running_mean": f"{prefix}proj.bn.running_mean",
            f"{prefix}proj.1.running_var": f"{prefix}proj.bn.running_var",
            f"{prefix}proj.1.num_batches_tracked": f"{prefix}proj.bn.num_batches_tracked",
        }
        for old_key, new_key in legacy.items():
            if old_key in state_dict and new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse concatenated [RGB, IR] features of shape (B, 2c, H, W) into (B, c, H, W)."""
        rgb, ir = x.chunk(2, 1)
        w = self.gate(x).sigmoid()
        return self.proj(w * rgb + (1 - w) * ir)

    def gate_stats(self, x: torch.Tensor) -> tuple[float, float]:
        """Return ``(mean, std)`` of the RGB gate weight for concatenated input ``x`` without touching forward state."""
        with torch.no_grad():
            w = self.gate(x).sigmoid()
            return float(w.mean()), float(w.std())

    def __repr__(self) -> str:
        """Return a readable representation including the single-modality channels."""
        return f"{self.__class__.__name__}(c1={self.c})"


class DiffGatedFusion(nn.Module):
    """Difference-aware gated RGB-IR fusion with independent per-modality gates and modality dropout.

    Compared with :class:`GatedFusion` this variant removes three practical limitations:
      1. **Independent gates**: each modality gets its own sigmoid gate (not a convex ``w``/``1 - w`` split), so the
         network can keep both modalities at full strength instead of suppressing one.
      2. **Difference branch**: the absolute cross-modal difference ``|F_rgb - F_ir|`` is concatenated with the gated
         features before the output projection, giving an explicit cue for where the modalities disagree.
      3. **Modality dropout**: during training, each sample independently drops RGB or IR with total probability ``p``
         (``p / 2`` each), forcing the fused representation to rely on either modality and discouraging gate collapse.

    Optional **FDG-lite** (``fdg=True``): the difference branch is modulated by a signed high-frequency gate. At P3,
    ``|F_rgb - F_ir|`` is ~99% low-frequency energy (per-image / coarse bias) while the high-frequency part carries
    most of the object-localised contrast; a 1-level Haar DWT separates the high-frequency subbands, an energy
    confidence down-weights noise-only positions, and a zero-initialised 1x1 head produces a bounded ``tanh`` gate
    ``1 + gamma * tanh(head(cue))`` applied per position and channel to the difference channels only. Low-frequency
    content is kept untouched and the gate starts at zero, so ``fdg=True`` is exactly the plain variant at init.

    Attributes:
        c (int): Channels of a single modality.
        p (float): Total per-sample modality-dropout probability used only while training.

    Examples:
        >>> m = DiffGatedFusion(64)
        >>> m(torch.zeros(1, 128, 80, 80)).shape
        torch.Size([1, 64, 80, 80])
        >>> DiffGatedFusion(64, fdg=True)(torch.zeros(1, 128, 80, 80)).shape
        torch.Size([1, 64, 80, 80])
    """

    # Class-level defaults so checkpoints pickled before the ablation switches were introduced still load and run.
    use_diff = True
    indep = True
    fdg = False
    fdg_gamma = 0.5
    fdg_eps = 1e-6
    gate_norm = False

    def __init__(
        self,
        c1: int,
        p: float = 0.1,
        use_diff: bool = True,
        indep: bool = True,
        fdg: bool = False,
        fdg_gamma: float = 0.5,
        gate_norm: bool = False,
    ):
        """Initialize the gates, difference-aware projection, optional FDG-lite gate head and dropout probability.

        Args:
            c1 (int): Channels of a single modality, i.e. half of the concatenated input channels.
            p (float): Total probability of dropping one modality per sample during training (split evenly).
            use_diff (bool): Whether to append the explicit difference branch ``|F_rgb - F_ir|`` (ablation switch).
            indep (bool): Whether to use two independent sigmoid gates; ``False`` falls back to the complementary
                ``w`` / ``1 - w`` gate (ablation switch).
            fdg (bool): Whether to enable the FDG-lite high-frequency confidence gate on the difference branch
                (zero-initialised: identical to ``fdg=False`` at initialization). Ignored when ``use_diff=False``.
            fdg_gamma (float): Maximum relative modulation of the difference channels by the signed gate
                (bounded in ``[1 - gamma, 1 + gamma]``; default 0.5).
            gate_norm (bool): Whether to instance-normalise the concatenated features before the gate conv. The raw
                P3 features have magnitudes in the hundreds, which drives the gate logits to +-300, saturates the
                sigmoid (97% of pixels at 0/1) and kills its gradient; normalising keeps the logits O(1) so the
                gates stay smooth and trainable.
        """
        super().__init__()
        self.c = c1
        self.p = float(p)
        self.use_diff = bool(use_diff)
        self.indep = bool(indep)
        self.fdg = bool(fdg)
        self.fdg_gamma = float(fdg_gamma)
        self.gate_norm = bool(gate_norm)
        self.gate = nn.Conv2d(2 * c1, 2 * c1 if self.indep else c1, 1)  # independent gates or one complementary gate
        nn.init.zeros_(self.gate.bias)
        self.out = Conv((3 if self.use_diff else 2) * c1, c1, 1)  # [gated RGB, gated IR, (|RGB - IR|)] -> fused
        if self.fdg and self.use_diff:
            # 1 -> c channel head on the confidence-weighted high-frequency difference cue; zero-init = identity.
            self.fdg_head = nn.Conv2d(1, c1, 1, bias=False)
            nn.init.zeros_(self.fdg_head.weight)

    def _fdg_gate(self, diff: torch.Tensor) -> torch.Tensor:
        """Return the signed high-frequency difference gate of shape ``(B, c, H, W)`` in ``(-1, 1)``.

        Uses one level of 2x2 Haar DWT on the channel-wise difference map: ``LH/HL/HH`` (detail / high-frequency
        subbands) are averaged into a half-resolution detail map, weighted by an energy confidence
        ``E / (1 + E)`` with ``E = hf / mean(hf)`` so near-inactive positions are suppressed, upsampled back to the
        feature resolution and passed through the zero-initialised 1x1 head and ``tanh``.
        """
        h, w = diff.shape[-2:]
        pad = (w % 2, h % 2)
        dp = F.pad(diff, (0, pad[0], 0, pad[1]), mode="replicate") if any(pad) else diff
        a, b, c, d = dp[..., 0::2, 0::2], dp[..., 0::2, 1::2], dp[..., 1::2, 0::2], dp[..., 1::2, 1::2]
        lh = 0.5 * (a - b + c - d)
        hl = 0.5 * (a + b - c - d)
        hh = 0.5 * (a - b - c + d)
        hf = (lh.abs() + hl.abs() + hh.abs()) / 3.0
        hfm = hf.mean(1, keepdim=True)  # (B, 1, H/2, W/2) channel-averaged detail energy
        energy = hfm / (hfm.mean(dim=(2, 3), keepdim=True) + self.fdg_eps)
        cue = hfm * (energy / (1.0 + energy))
        if (cue.shape[-2], cue.shape[-1]) != (h, w):
            cue = F.interpolate(cue, size=(h, w), mode="bilinear", align_corners=False)
        return torch.tanh(self.fdg_head(cue))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse concatenated [RGB, IR] features of shape (B, 2c, H, W) into (B, c, H, W)."""
        if self.training and self.p > 0:
            x = _drop_modality(x, self.p)
        rgb, ir = x.chunk(2, 1)
        z = x
        if self.gate_norm:
            z = F.instance_norm(z.float()).to(z.dtype)  # per-sample channel standardisation keeps gate logits O(1)
        g = self.gate(z)
        if self.indep:
            g_rgb, g_ir = g.chunk(2, 1)
            gated_rgb = g_rgb.sigmoid() * rgb
            gated_ir = g_ir.sigmoid() * ir
        else:
            w = g.sigmoid()
            gated_rgb = w * rgb
            gated_ir = (1 - w) * ir
        if self.use_diff:
            diff = (rgb - ir).abs()
            head = getattr(self, "fdg_head", None)
            if head is not None:
                diff = diff * (1.0 + float(getattr(self, "fdg_gamma", 0.5)) * self._fdg_gate(diff))
            return self.out(torch.cat((gated_rgb, gated_ir, diff), 1))
        return self.out(torch.cat((gated_rgb, gated_ir), 1))

    def gate_stats(self, x: torch.Tensor) -> tuple[float, float]:
        """Return ``(mean, std)`` of the RGB gate weight for concatenated input ``x``."""
        with torch.no_grad():
            z = F.instance_norm(x.float()).to(x.dtype) if self.gate_norm else x
            g = self.gate(z)
            w = (g.chunk(2, 1)[0] if self.indep else g).sigmoid()
            return float(w.mean()), float(w.std())

    def __repr__(self) -> str:
        """Return a readable representation including channels, dropout probability and ablation switches."""
        return (
            f"{self.__class__.__name__}(c1={self.c}, p={self.p}, use_diff={self.use_diff}, "
            f"indep={self.indep}, fdg={getattr(self, 'fdg', False)}, gamma={getattr(self, 'fdg_gamma', 0.5)}, "
            f"gate_norm={getattr(self, 'gate_norm', False)})"
        )


class IRRefineFusion(nn.Module):
    """Lightweight P4 refinement of the fused single stream with an IR bypass.

    The main P4 feature ``main`` (already fused at P3 and carried by the shared single-stream backbone) is refined by a
    parallel IR feature ``ir`` computed directly from the IR P3 stem through one stride-2 convolution. Two zero-initialised
    branches start as an exact identity and learn a bounded residual correction:

    * a low-rank channel gate ``alpha = tanh(W2 SiLU(W1 IN([main, ir])))`` mixing ``ir`` into ``main`` per channel,
      where ``IN`` is per-sample instance normalisation so the logits stay O(1) (the raw P4 features have magnitudes in
      the hundreds and would otherwise saturate the activation);
    * a normalised spatial difference prior ``dn = |main - ir| / mean(|main - ir|)`` projected to channels by a 1x1
      convolution, scaled by ``gamma``.

    ``out = main + alpha * (ir - main) + gamma * tanh(diff_head(dn))``.

    Args:
        c1 (int): Channels of both the main and the IR bypass feature maps.
        mid (int): Hidden width of the low-rank gate (default 64).
        gamma (float): Maximum magnitude of the difference prior residual (default 0.5).
    """

    def __init__(self, c1: int, mid: int = 64, gamma: float = 0.5):
        """Initialize the low-rank gate and the difference head with zero weights."""
        super().__init__()
        self.c = c1
        self.mid = int(mid)
        self.gamma = float(gamma)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * c1, self.mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.mid, c1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.diff_head = nn.Conv2d(1, c1, 1, bias=False)
        nn.init.zeros_(self.diff_head.weight)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Refine ``main`` with the IR bypass feature: inputs are ``[main, ir]`` of shape (B, c, H, W)."""
        main, ir = x
        z = torch.cat((main, ir), 1)
        zn = F.instance_norm(z.float()).to(z.dtype)
        alpha = torch.tanh(self.gate(zn))  # zero at init -> identity
        out = main + alpha * (ir - main)
        d = (main - ir).abs().mean(1, keepdim=True)
        dn = d / (d.mean(dim=(2, 3), keepdim=True) + 1e-6)
        out = out + self.gamma * torch.tanh(self.diff_head(dn))
        return out

    def __repr__(self) -> str:
        """Return a readable representation with channels, gate width and residual scale."""
        return f"{self.__class__.__name__}(c1={self.c}, mid={self.mid}, gamma={self.gamma})"


class SRReconGate(nn.Module):
    """Self-reconstruction guided gating of the fused P3 feature (SR-TOD inspired, dual RGB/IR reconstruction).

    A lightweight decoder reconstructs the RGB and IR inputs from the fused P3 feature at ``imgsz / 4`` resolution.
    The per-modality reconstruction errors ``D_rgb = mean_c |RGB_rec - RGB|`` and ``D_ir = mean_c |IR_rec - IR|``
    are pooled back to the P3 resolution and passed to a difference-guided feature enhancement (DGFE) module: the
    normalised error maps are softly binarised with a learnable threshold, summarised by channel pooling, and mapped
    by a small MLP plus a 1x1 conv into a per-pixel, per-channel multiplicative gate. Because the last layer of the
    DGFE is zero-initialised, the gate starts at exactly 1 and the module is an identity at initialisation.

    During training the module also stores the reconstruction loss ``MSE(RGB_rec, RGB) + MSE(IR_rec, IR)`` in
    ``_aux_loss`` (cleared by the model loss after it is added to the detection loss), so no dataset change is needed.

    Args:
        c1 (int): Channels of the fused P3 feature.
        mid (int): Hidden width of the shared decoder trunk (default 96).
        recon_w (float): Weight of the reconstruction auxiliary loss relative to the detection loss (default 0.5).
        hidden (int): DGFE channel MLP width. Set to 0 for auxiliary reconstruction without feature gating.
        tau (float): Initial value of the learnable soft-binarisation threshold on the normalised difference maps.
    """

    def __init__(self, c1: int, mid: int = 96, recon_w: float = 0.5, hidden: int = 32, tau: float = 0.5):
        """Initialize the dual reconstruction decoder and the zero-initialised DGFE gate."""
        super().__init__()
        self.c = c1
        self.mid = int(mid)
        self.recon_w = float(recon_w)
        self._aux_loss = None
        head_ch = max(self.mid // 2, 16)
        self.trunk = nn.Sequential(Conv(c1, self.mid, 1), Conv(self.mid, self.mid, 3))
        self.up = Conv(self.mid, self.mid, 3)
        self.rgb_head = nn.Sequential(Conv(self.mid, head_ch, 3), nn.Conv2d(head_ch, 3, 1))
        self.ir_head = nn.Sequential(Conv(self.mid, head_ch, 3), nn.Conv2d(head_ch, 3, 1))
        for head in (self.rgb_head, self.ir_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)  # sigmoid(0) = 0.5: starts at the mean grey level
        if hidden == 0:
            self.dgfe_spatial = None
            return
        self.tau = nn.Parameter(torch.tensor(float(tau)))
        self.raw_temp = nn.Parameter(torch.tensor(math.log(math.expm1(9.0))))  # softplus(.) + 1 = 10 sharpness
        self.dgfe_spatial = nn.Conv2d(4, c1, 1)
        nn.init.zeros_(self.dgfe_spatial.weight)
        nn.init.zeros_(self.dgfe_spatial.bias)
        self.dgfe_mlp = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, c1))
        nn.init.zeros_(self.dgfe_mlp[-1].weight)
        nn.init.zeros_(self.dgfe_mlp[-1].bias)

    def _reconstruct(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode the fused P3 feature into RGB and IR images at twice the P3 resolution."""
        f = self.trunk(feat)
        f = F.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)
        f = self.up(f)
        return torch.sigmoid(self.rgb_head(f)), torch.sigmoid(self.ir_head(f))

    def _dgfe(self, d: torch.Tensor) -> torch.Tensor:
        """Return the DGFE multiplicative gate ``(B, c, H, W)`` in ``(0, 2)`` from the two difference maps."""
        dn = d / (d.mean(dim=(2, 3), keepdim=True) + 1e-6)  # scale-invariant error, mean 1 per map and sample
        temp = (F.softplus(self.raw_temp) + 1.0).to(d.dtype)
        m = torch.sigmoid(temp * (dn - self.tau.to(d.dtype)))  # soft binarisation with learnable threshold
        desc = torch.cat((dn, m), 1)  # (B, 4, H, W): [D_rgb, D_ir, mask_rgb, mask_ir]
        logit = self.dgfe_spatial(desc) + self.dgfe_mlp(desc.mean(dim=(2, 3)))[..., None, None]
        return 2.0 * torch.sigmoid(logit)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Gate the fused P3 feature with DGFE; inputs are ``[feat (B, c, H, W), img (B, 6, 4H, 4W)]``."""
        feat, img = x
        if self.dgfe_spatial is None and not self.training:
            return feat
        rgb_rec, ir_rec = self._reconstruct(feat)
        h, w = rgb_rec.shape[-2:]
        tgt = F.avg_pool2d(img.float(), kernel_size=img.shape[-2] // h)
        rgb_t, ir_t = tgt[:, :3], tgt[:, 3:]
        rgb_f, ir_f = rgb_rec.float(), ir_rec.float()
        recon = F.mse_loss(rgb_f, rgb_t) + F.mse_loss(ir_f, ir_t)
        if self.training and torch.is_grad_enabled():
            self._aux_loss = recon
        if self.dgfe_spatial is None:
            return feat
        d = torch.cat(((rgb_f - rgb_t).abs().mean(1, keepdim=True), (ir_f - ir_t).abs().mean(1, keepdim=True)), 1)
        if d.shape[-2:] != feat.shape[-2:]:
            d = F.adaptive_avg_pool2d(d, feat.shape[-2:])
        gate = self._dgfe(d.to(feat.dtype))
        return feat * gate.to(feat.dtype)

    def __repr__(self) -> str:
        """Return a readable representation including channels, decoder width and auxiliary loss weight."""
        return f"{self.__class__.__name__}(c1={self.c}, mid={self.mid}, recon_w={self.recon_w})"



class DySample(nn.Module):
    """Content-aware dynamic upsampling (DySample, CVPR 2024).

    Instead of nearest-neighbour interpolation, which copies pixels (and therefore the errors/aliasing of low-resolution
    features) into the upsampled map, DySample predicts a small per-pixel sampling offset with a 1x1 convolution and
    resamples the input with bilinear grid sampling at the learned sub-pixel positions. It has very few parameters
    (a single 1x1 conv with ``2 * groups * scale ** 2`` output channels) and is channel-preserving, so it is a drop-in
    replacement for ``nn.Upsample`` in the PAN-FPN top-down path. Because the offset conv is initialized to zero, the
    initial sampling grid is the regular sub-pixel grid, i.e. the layer starts as a (bilinear) upsampler and smoothly
    adapts to the features during training.

    Reference:
        Liu et al., "Learning to Upsample by Learning to Sample", ICCV 2024. https://arxiv.org/abs/2308.15085

    Args:
        c1 (int): Number of input (and output) channels.
        scale (int): Upsampling factor (default 2).
        groups (int): Number of channel groups, each with its own sampling offsets (default 4).

    Examples:
        >>> m = DySample(128, 2)
        >>> m(torch.randn(1, 128, 40, 40)).shape
        torch.Size([1, 128, 80, 80])
    """

    def __init__(self, c1: int, scale: int = 2, groups: int = 4):
        """Initialize the offset predictor and the regular sub-pixel sampling grid."""
        super().__init__()
        assert scale >= 1, f"scale must be >= 1, got {scale}"
        assert c1 >= groups and c1 % groups == 0, f"c1={c1} must be divisible by groups={groups}"
        self.c = c1
        self.scale = int(scale)
        self.groups = int(groups)
        out_channels = 2 * self.groups * self.scale**2
        self.offset = nn.Conv2d(c1, out_channels, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        # Regular sub-pixel grid in input-pixel units, e.g. scale=2 -> [(-0.25, 0.25), (0.25, -0.25)].
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1, dtype=torch.float32) / self.scale
        init = torch.stack(torch.meshgrid(h, h, indexing="ij")).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)
        self.register_buffer("init_pos", init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample ``x`` by ``scale`` with learned sub-pixel sampling offsets."""
        dtype = x.dtype
        b, _, h, w = x.shape
        offset = self.offset(x).to(dtype)  # (B, 2 * groups * scale^2, H, W)
        offset = offset * 0.25 + self.init_pos.to(dtype)  # (B, 2, groups * scale^2, H, W)
        offset = offset.view(b, 2, -1, h, w)

        coords_h = torch.arange(h, device=x.device, dtype=dtype) + 0.5
        coords_w = torch.arange(w, device=x.device, dtype=dtype) + 0.5
        coords = torch.stack(torch.meshgrid(coords_w, coords_h, indexing="ij")).transpose(1, 2)  # (2, H, W)
        coords = coords.unsqueeze(0).unsqueeze(2)  # (1, 2, 1, H, W); channel 0 = x, channel 1 = y in pixel units
        normalizer = x.new_tensor([w, h], dtype=dtype).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1  # normalize to [-1, 1] for grid_sample
        s = self.scale
        coords = F.pixel_shuffle(coords.reshape(b, -1, h, w), s)  # (B, 2 * groups, sH, sW)
        coords = coords.view(b, 2, -1, s * h, s * w).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        out = F.grid_sample(
            x.reshape(b * self.groups, -1, h, w),
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )
        return out.view(b, -1, s * h, s * w)

    def __repr__(self) -> str:
        """Return a readable representation including channels, scale and groups."""
        return f"{self.__class__.__name__}(c1={self.c}, scale={self.scale}, groups={self.groups})"



class WeightedFusionConcat(nn.Module):
    """BiFPN fast-normalised weighted fusion with AFPN adaptive spatial weights, followed by channel concatenation.

    Drop-in replacement for ``Concat`` along the PAN-FPN neck. Two complementary re-weightings are applied to every
    branch before concatenating along the channel dimension:

    1. BiFPN fast normalised fusion (Tan et al., EfficientDet): a learnable scalar ``v_i`` per branch, with
       ``w_i = N * ReLU(v_i) / (sum_j ReLU(v_j) + eps)`` so the weights are positive, normalised and average to 1
       (the layer therefore reduces exactly to plain ``Concat`` at initialisation when all ``v_i = 1``).
    2. AFPN adaptive spatial fusion (Yang et al., AFPN): a zero-initialised 1x1 convolution per branch predicts a
       single-channel spatial logit; the logits are softmax-normalised across branches and rescaled by ``N`` so the
       per-pixel weight maps also start at exactly 1 and later let the network decide, pixel by pixel, which scale
       (e.g. high-resolution P3 detail vs. upsampled P4 semantics) should dominate at each position.

    Output channels are the sum of all branch channels, so the following ``C3k2`` is unchanged.

    Args:
        channels (list[int]): Number of channels of every input branch.
        eps (float): Numerical stabiliser for the normalised scalar weights.

    Examples:
        >>> m = WeightedFusionConcat([128, 128])
        >>> y = m([torch.randn(1, 128, 40, 40), torch.randn(1, 128, 40, 40)])
        >>> y.shape
        torch.Size([1, 256, 40, 40])
    """

    def __init__(self, channels: list[int] | tuple[int, ...], eps: float = 1e-4):
        """Initialise identity-equivalent weights and zero-initialised spatial logits."""
        super().__init__()
        self.channels = [int(c) for c in channels]
        self.eps = float(eps)
        # BiFPN scalar fusion weights (raw logits, ReLU + normalise in forward).
        self.weight = nn.Parameter(torch.ones(len(self.channels)))
        # AFPN spatial logits: one zero-initialised 1x1 conv per branch -> 1-channel map.
        self.spatial = nn.ModuleList()
        for c in self.channels:
            conv = nn.Conv2d(c, 1, 1)
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
            self.spatial.append(conv)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Scale every branch with its scalar and spatial weights, then concatenate along channels."""
        n = len(x)
        v = self.weight.clamp(min=0.0)
        w = n * v / (v.sum() + self.eps)  # mean ~1 at init (all ones)
        logits = torch.cat([g(xi).float() for g, xi in zip(self.spatial, x)], dim=1)  # (B, N, H, W)
        maps = n * torch.softmax(logits, dim=1)  # (B, N, H, W), ~1 per branch at init
        outs = []
        for i, xi in enumerate(x):
            scale = w[i].to(xi.dtype) * maps[:, i : i + 1].to(xi.dtype)
            outs.append(xi * scale)
        return torch.cat(outs, dim=1)

    def __repr__(self) -> str:
        """Return a readable representation including the branch channel list."""
        return f"{self.__class__.__name__}(channels={self.channels})"


class ADD(nn.Module):
    """Element-wise sum of the two modality streams at the same scale.

    Used once per detection level to merge the RGB and IR streams after their cross-modal exchange, keeping the channel
    count unchanged so the single-stream neck follows without any projection.

    Examples:
        >>> m = ADD()
        >>> m([torch.zeros(1, 64, 80, 80), torch.zeros(1, 64, 80, 80)]).shape
        torch.Size([1, 64, 80, 80])
    """

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Return the sum of the two stream feature maps."""
        return x[0] + x[1]


class ScharrConv(nn.Module):
    """Fixed Scharr edge detector applied per channel.

    The kernels are non-trainable, so the layer injects a hand-crafted edge prior that highlights thin structures
    (poles, wires, pedestrians at night) which are easily lost by learned downsampling.
    """

    def __init__(self, ch: int):
        """Initialize the fixed Scharr kernels.

        Args:
            ch (int): Number of channels of the input and output feature maps.
        """
        super().__init__()
        gx = torch.tensor([[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=torch.float32)
        gy = torch.tensor([[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=torch.float32)
        self.conv_x = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.conv_y = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.conv_x.weight.data = gx.repeat(ch, 1, 1, 1)
        self.conv_y.weight.data = gy.repeat(ch, 1, 1, 1)
        self.conv_x.weight.requires_grad_(False)
        self.conv_y.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the averaged horizontal and vertical Scharr responses."""
        return 0.5 * (self.conv_x(x) + self.conv_y(x))


class FreqSpatial(nn.Module):
    """Spatial-frequency dual-domain feature enhancement.

    A Scharr branch refines edges in the spatial domain while a real-FFT branch applies a learned 3x3 convolution on
    the concatenated real/imaginary spectrum, restoring low-contrast structures that downsampling attenuates.
    """

    def __init__(self, ch: int):
        """Initialize the spatial and spectral branches.

        Args:
            ch (int): Number of channels of the input and output feature maps.
        """
        super().__init__()
        self.sed = ScharrConv(ch)
        self.spatial_conv1 = Conv(ch, ch)
        self.spatial_conv2 = Conv(ch, ch)
        self.fft_conv = Conv(2 * ch, 2 * ch, 3)
        self.fft_conv2 = Conv(ch, ch, 3)
        self.final_conv = Conv(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance the input feature map in the spatial and frequency domains."""
        b, c, h, w = x.shape
        fc = w // 2 + 1  # rfft2 frequency width

        spatial = self.spatial_conv2(self.spatial_conv1(self.sed(x)) + x)

        # cuFFT in half precision only supports power-of-two sizes, so the transforms always run in fp32
        fft = torch.fft.rfft2(x.float(), norm="ortho")
        fft = torch.cat((fft.real.unsqueeze(-1), fft.imag.unsqueeze(-1)), dim=-1)  # (B, C, H, FC, 2)
        fft = self.fft_conv(fft.permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, fc).to(x.dtype))
        fft = fft.reshape(b, c, 2, h, fc).permute(0, 1, 3, 4, 2).contiguous().float()  # (B, C, H, FC, 2)
        fft = torch.fft.irfft2(torch.view_as_complex(fft), s=(h, w), norm="ortho").to(x.dtype)

        return self.final_conv(spatial + self.fft_conv2(fft))


class SFEM(C2f):
    """Spatial-Frequency Enhancement Module, a C2f whose inner blocks are :class:`FreqSpatial`.

    Used on the appearance (RGB) stream, where colour and texture cues of thin structures are easily washed out.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize SFEM.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of FreqSpatial blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(FreqSpatial(self.c) for _ in range(n))


class ConvolutionalGLU(nn.Module):
    """Convolutional gated linear unit with a residual connection."""

    def __init__(
        self,
        c1: int,
        hidden: int | None = None,
        c2: int | None = None,
        act: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ):
        """Initialize the gated linear unit.

        Args:
            c1 (int): Input channels.
            hidden (int, optional): Hidden channels, defaults to 2/3 of the input channels.
            c2 (int, optional): Output channels, defaults to the input channels.
            act (type[nn.Module]): Activation of the depthwise convolution.
            drop (float): Dropout probability.
        """
        super().__init__()
        c2 = c2 or c1
        hidden = int(2 * (hidden or c1) / 3)
        self.fc1 = nn.Conv2d(c1, hidden * 2, 1)
        self.dwconv = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True), act())
        self.fc2 = nn.Conv2d(hidden, c2, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated depthwise convolution and add the residual."""
        u, v = self.fc1(x).chunk(2, dim=1)
        return x + self.drop(self.fc2(self.drop(self.dwconv(u) * v)))


class AdaptiveMultiKernelConv2d(nn.Module):
    """Depthwise convolution mixing square and 1-D band kernels with per-image kernel weights."""

    def __init__(self, ch: int, square_kernel_size: int = 3, band_kernel_size: int = 11):
        """Initialize the three depthwise kernels and their weight predictor.

        Args:
            ch (int): Number of channels.
            square_kernel_size (int): Kernel size of the square depthwise branch.
            band_kernel_size (int): Kernel size of the horizontal and vertical band branches.
        """
        super().__init__()
        self.dwconv = nn.ModuleList(
            (
                nn.Conv2d(ch, ch, square_kernel_size, padding=square_kernel_size // 2, groups=ch),
                nn.Conv2d(ch, ch, (1, band_kernel_size), padding=(0, band_kernel_size // 2), groups=ch),
                nn.Conv2d(ch, ch, (band_kernel_size, 1), padding=(band_kernel_size // 2, 0), groups=ch),
            )
        )
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.SiLU()
        self.dkw = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, 3 * ch, 1))  # dynamic kernel weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix the three depthwise responses with softmax-normalized per-image weights."""
        w = self.dkw(x).reshape(x.shape[0], 3, -1, 1, 1).softmax(dim=1)
        return self.act(self.bn(sum(self.dwconv[i](x) * w[:, i] for i in range(3))))


class AdaptiveMultiKernelDWConv(nn.Module):
    """Split the channels into groups, apply an adaptive multi-kernel conv per group and fuse with 1x1."""

    def __init__(self, ch: int = 256, kernels: tuple[int, ...] = (3, 5)):
        """Initialize the per-group adaptive convolutions.

        Args:
            ch (int): Number of channels.
            kernels (tuple[int, ...]): Square kernel size of each group.
        """
        super().__init__()
        self.convs = nn.ModuleList(AdaptiveMultiKernelConv2d(ch // len(kernels), k, 3 * k + 2) for k in kernels)
        self.conv_1x1 = Conv(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one adaptive multi-kernel convolution per channel group."""
        x = torch.cat([c(xi) for c, xi in zip(self.convs, x.chunk(len(self.convs), 1))], 1)
        return self.conv_1x1(x)


class AdaptiveMixerBlock(nn.Module):
    """Pre-norm block alternating an adaptive multi-kernel mixer and a convolutional GLU, with layer scaling."""

    def __init__(self, dim: int):
        """Initialize the mixer block.

        Args:
            dim (int): Number of channels.
        """
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mixer = AdaptiveMultiKernelDWConv(dim)
        self.mlp = ConvolutionalGLU(dim)
        self.layer_scale_1 = nn.Parameter(1e-2 * torch.ones(dim), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(dim), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the mixer and the GLU with layer-scaled residuals."""
        x = x + self.layer_scale_1.view(1, -1, 1, 1) * self.mixer(self.norm1(x))
        return x + self.layer_scale_2.view(1, -1, 1, 1) * self.mlp(self.norm2(x))


class AFAB(C3k):
    """C3k variant whose inner blocks are :class:`AdaptiveMixerBlock`."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5, k: int = 3):
        """Initialize AFAB.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of AdaptiveMixerBlocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size of the C3k convolutions.
        """
        super().__init__(c1, c2, n, shortcut, g, e, k)
        self.m = nn.Sequential(*(AdaptiveMixerBlock(int(c2 * e)) for _ in range(n)))


class IR_AFAB(C3k2):
    """Adaptive Frequency-Aware Block for the infrared stream, a C3k2 built from adaptive kernels.

    Thermal targets are low-texture blobs of varying scale; the adaptive multi-kernel mixer keeps square (compact
    targets) and elongated (horizon, rails, wires) responses selectable per image instead of fixing one kernel size.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, g: int = 1, shortcut: bool = True
    ):
        """Initialize IR_AFAB.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of inner blocks.
            c3k (bool): Whether to build C3k blocks instead of plain AdaptiveMixerBlocks.
            e (float): Expansion ratio.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, c3k, e, g=g, shortcut=shortcut)
        self.m = nn.ModuleList(
            AFAB(self.c, self.c, 2, shortcut, g) if c3k else AdaptiveMixerBlock(self.c) for _ in range(n)
        )
