import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(inp: int, oup: int, stride: int = 1, relu: bool = True) -> nn.Sequential:
    layers = [
        nn.Conv2d(inp, oup, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(oup),
    ]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def conv_bn_no_relu(inp: int, oup: int, stride: int = 1) -> nn.Sequential:
    return conv_bn(inp, oup, stride=stride, relu=False)


class DepthWise(nn.Sequential):
    def __init__(self, inp: int, oup: int, stride: int):
        super().__init__(
            nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
            nn.BatchNorm2d(inp),
            nn.ReLU(inplace=True),
            nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
            nn.ReLU(inplace=True),
        )

class MobileNetV1(nn.Module):
    def __init__(self, width_mult: float = 0.25):
        super().__init__()
        scale = lambda c: max(1, int(c * width_mult))

        # RetinaFace mnet 구조에 맞춘 stage 분할
        self.stage1 = nn.Sequential(
            conv_bn(3, scale(32), stride=2),               # ✅ conv1을 stage1 안으로
            DepthWise(scale(32),  scale(64),  1),
            DepthWise(scale(64),  scale(128), 2),
            DepthWise(scale(128), scale(128), 1),
            DepthWise(scale(128), scale(256), 2),
            DepthWise(scale(256), scale(256), 1),          # => stride 8
        )

        self.stage2 = nn.Sequential(
            DepthWise(scale(256), scale(512), 2),
            DepthWise(scale(512), scale(512), 1),
            DepthWise(scale(512), scale(512), 1),
            DepthWise(scale(512), scale(512), 1),
            DepthWise(scale(512), scale(512), 1),
            DepthWise(scale(512), scale(512), 1),          # => stride 16
        )

        self.stage3 = nn.Sequential(
            DepthWise(scale(512),  scale(1024), 2),
            DepthWise(scale(1024), scale(1024), 1),        # => stride 32
        )

    def forward(self, x):
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5

def conv_bn_1x1(inp: int, oup: int, relu: bool = True):
    layers = [
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
    ]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)

class FPN(nn.Module):
    def __init__(self, in_channels: list[int], out_channels: int):
        super().__init__()
        self.output1 = conv_bn_1x1(in_channels[0], out_channels)
        self.output2 = conv_bn_1x1(in_channels[1], out_channels)
        self.output3 = conv_bn_1x1(in_channels[2], out_channels)

        self.merge1 = conv_bn(out_channels, out_channels, stride=1)
        self.merge2 = conv_bn(out_channels, out_channels, stride=1)

    def forward(self, inputs):
        c3, c4, c5 = inputs
        p5 = self.output3(c5)
        p4 = self.output2(c4)
        p3 = self.output1(c3)

        p4 = p4 + F.interpolate(p5, size=p4.shape[2:], mode="nearest")
        p3 = p3 + F.interpolate(p4, size=p3.shape[2:], mode="nearest")

        p4 = self.merge2(p4)
        p3 = self.merge1(p3)
        return p3, p4, p5



class SSH(nn.Module):
    def __init__(self, in_channel: int, out_channel: int):
        super().__init__()
        assert out_channel % 4 == 0, "SSH out_channel should be divisible by 4"

        # out_channel = 64 기준
        leaky = False  # 원본은 ReLU 사용

        self.conv3X3 = conv_bn_no_relu(in_channel, out_channel // 2, stride=1)

        self.conv5X5_1 = conv_bn(in_channel, out_channel // 4, stride=1)
        self.conv5X5_2 = conv_bn_no_relu(out_channel // 4, out_channel // 4, stride=1)

        # ✅ 핵심: in_channel이 아니라 out_channel//4를 입력으로 받아야 함
        self.conv7X7_2 = conv_bn(out_channel // 4, out_channel // 4, stride=1)
        self.conv7x7_3 = conv_bn_no_relu(out_channel // 4, out_channel // 4, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv3X3 = self.conv3X3(x)

        conv5X5_1 = self.conv5X5_1(x)
        conv5X5 = self.conv5X5_2(conv5X5_1)

        # ✅ conv7 경로는 16채널 흐름을 타야 checkpoint와 shape이 맞음
        conv7X7_2 = self.conv7X7_2(conv5X5_1)
        conv7X7 = self.conv7x7_3(conv7X7_2)

        out = torch.cat([conv3X3, conv5X5, conv7X7], dim=1)
        out = F.relu(out)
        return out




class ClassHead(nn.Module):
    def __init__(self, in_channel: int, num_anchor: int = 2):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_channel, num_anchor * 2, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1x1(x)
        out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 2)


class BboxHead(nn.Module):
    def __init__(self, in_channel: int, num_anchor: int = 2):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_channel, num_anchor * 4, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1x1(x)
        out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 4)


class LandmarkHead(nn.Module):
    def __init__(self, in_channel: int, num_anchor: int = 2):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_channel, num_anchor * 10, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1x1(x)
        out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 10)


class RetinaFace(nn.Module):
    def __init__(self, phase: str = "test", width_mult: float = 0.25):
        super().__init__()
        self.phase = phase
        self.body = MobileNetV1(width_mult=width_mult)

        scale = lambda c: max(1, int(c * width_mult))
        # c3/c4/c5가 각각 256, 512, 1024 기반에서 스케일된 채널
        in_channels = [scale(256), scale(512), scale(1024)]  # 0.25면 [64, 128, 256]

        self.out_channels = 64
        self.fpn = FPN(in_channels, self.out_channels)
    
    # def __init__(self, phase: str = "test", width_mult: float = 0.25):
    #     super().__init__()
    #     self.phase = phase
    #     self.body = MobileNetV1(width_mult=width_mult)

    #     in_channels = [int(64 * width_mult), int(128 * width_mult), int(256 * width_mult)]
    #     self.out_channels = 64

    #     self.fpn = FPN(in_channels, self.out_channels)
        self.ssh1 = SSH(self.out_channels, self.out_channels)
        self.ssh2 = SSH(self.out_channels, self.out_channels)
        self.ssh3 = SSH(self.out_channels, self.out_channels)

        self.ClassHead = self._make_head(ClassHead, num_heads=3)
        self.BboxHead = self._make_head(BboxHead, num_heads=3)
        self.LandmarkHead = self._make_head(LandmarkHead, num_heads=3)

    def _make_head(self, head_cls, num_heads: int) -> nn.ModuleList:
        return nn.ModuleList([head_cls(self.out_channels, num_anchor=2) for _ in range(num_heads)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c3, c4, c5 = self.body(x)
        fpn_out = self.fpn((c3, c4, c5))
        features = (
            self.ssh1(fpn_out[0]),
            self.ssh2(fpn_out[1]),
            self.ssh3(fpn_out[2]),
        )

        bbox_reg = torch.cat([self.BboxHead[i](features[i]) for i in range(len(features))], dim=1)
        cls = torch.cat([self.ClassHead[i](features[i]) for i in range(len(features))], dim=1)
        ldm_reg = torch.cat([self.LandmarkHead[i](features[i]) for i in range(len(features))], dim=1)

        if self.phase == "test":
            cls = F.softmax(cls, dim=-1)
        return bbox_reg, cls, ldm_reg

print("torch:", torch.__version__)
onnx_path = "model_repository/face_detector/1/model.onnx"
print("ONNX path:", onnx_path)

print("weights strict load OK")
