import torch
import torch.nn as nn
import torch.nn.functional as F


class FusedConv(nn.Module):
    """conv -> BatchNorm [-> + skip] [-> ReLU], with the BatchNorm folded into the convolution."""

    def __init__(self, conv, bn):
        super().__init__()
        assert conv.bias is None                              # true for every convolution of resnet.py
        # BatchNorm in eval mode is  y = (x - running_mean) * scale + bn.bias
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        weight = (conv.weight.double() * scale.view(-1, 1, 1, 1)).float()
        bias = (bn.bias.double() - bn.running_mean.double() * scale).float()
        self.args = (conv.stride, conv.padding, conv.dilation, conv.groups)
        self.register_buffer('weight', weight, persistent=False)
        self.register_buffer('bias', bias, persistent=False)
        # FP16 copies for cuDNN. A channels_last weight makes cuDNN work, and answer, channels_last.
        self.register_buffer('weight_h', weight.half().contiguous(memory_format=torch.channels_last), persistent=False)
        self.register_buffer('bias_h', bias.half(), persistent=False)
        assert torch.isfinite(self.weight_h).all() and torch.isfinite(self.bias_h).all(), 'folded weights overflow FP16'

    def forward(self, x, skip=None, relu=True):
        if x.is_cuda and torch.is_autocast_enabled('cuda'):   # autocast casts the input of an ordinary convolution;
            x = x.to(torch.get_autocast_dtype('cuda'))        # it does not know the fused calls below
        half = x.dtype == torch.float16 and self.weight_h.dtype == torch.float16   # (model.float() would turn the copies into FP32)
        w, b = (self.weight_h, self.bias_h) if half else (self.weight, self.bias)
        if half and x.shape[1] == 3:                          # RGB stem: give cuDNN 4 channels, channels_last (a zero
            x = F.pad(x, (0, 0, 0, 0, 0, 1)).contiguous(memory_format=torch.channels_last)  # channel, zero weights)
            w = F.pad(w, (0, 0, 0, 0, 0, 1)).contiguous(memory_format=torch.channels_last)  # it would pad them itself
        if relu and half and torch.backends.cudnn.is_acceptable(x):
            if skip is None:
                return torch.cudnn_convolution_relu(x, w, b, *self.args)
            return torch.cudnn_convolution_add_relu(x, w, skip, 1.0, b, *self.args)
        x = F.conv2d(x, w, b, *self.args)                     # fall-back: the same result from separate kernels
        if skip is not None:
            x = x + skip
        return F.relu(x) if relu else x


class FusedBlock(nn.Module):
    """A BasicBlock or Bottleneck of resnet.py, built from FusedConv."""

    def __init__(self, block):
        super().__init__()
        pairs = [(block.conv1, block.bn1), (block.conv2, block.bn2)]
        if hasattr(block, 'conv3'):                           # Bottleneck
            pairs.append((block.conv3, block.bn3))
        self.convs = nn.ModuleList(FusedConv(conv, bn) for conv, bn in pairs)
        self.downsample = FusedConv(*block.downsample) if block.downsample is not None else None
        if self.downsample is not None:   # its bias moves into the last convolution, where cuDNN adds it:
            last, ds = self.convs[-1], self.downsample   # one full pass over the skip tensor less
            last.bias += ds.bias
            last.bias_h = last.bias.half()
            ds.bias = ds.bias_h = None

    def forward(self, x):
        skip = x if self.downsample is None else self.downsample(x, relu=False)
        for conv in self.convs[:-1]:
            x = conv(x)
        return self.convs[-1](x, skip)                        # the last one adds the skip connection


class Conv1x1(nn.Module):
    """A 1x1 convolution as a matrix product (weight x pixels): it reads a channels_last feature map
    as it is and returns the ordinary layout, with no conversion pass in between."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        n, c, h, w = x.shape
        if n != 1 or x.is_contiguous():                       # a batch, or the ordinary layout: the convolution itself
            return self.conv(x)
        pixels = x.permute(0, 2, 3, 1).reshape(h * w, c)      # the channels_last memory as (pixels, channels)
        out = torch.addmm(self.conv.bias[:, None], self.conv.weight.flatten(1), pixels.t())
        return out.view(1, -1, h, w)                          # (out_channels, pixels) is the ordinary layout


@torch.no_grad()
def fuse_encoders(model):
    """Call once, after the weights are loaded and before torch.compile."""
    if isinstance(model.pixel_encoder.conv1, FusedConv):      # already fused
        return model
    if not torch.backends.cudnn.is_acceptable(next(model.parameters())):
        return model                                          # no CUDA or no cuDNN (CPU, MPS): nothing to gain, model untouched
    for enc, stages in ((model.pixel_encoder, ('res2', 'layer2', 'layer3')),
                        (model.mask_encoder, ('layer1', 'layer2', 'layer3'))):
        enc.conv1 = FusedConv(enc.conv1, enc.bn1)             # conv1 now includes bn1 and the ReLU
        enc.bn1 = enc.relu = nn.Identity()                    # (ReLU before or after the max-pool: same result)
        for name in stages:
            setattr(enc, name, nn.Sequential(*[FusedBlock(block) for block in getattr(enc, name)]))
    # the five 1x1 convolutions that read the frame encoder's f16, f8, f4 and f2
    model.pix_feat_proj = Conv1x1(model.pix_feat_proj)
    model.key_proj.pix_feat_proj = Conv1x1(model.key_proj.pix_feat_proj)
    transforms = model.mask_decoder.decoder_feat_proc.transforms
    for i in range(3):                                        # transforms[3] reads the image itself
        transforms[i] = Conv1x1(transforms[i])
    return model
