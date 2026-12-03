import torch


_SIGN_CONSTS = {}


def _binarize(x):
    # sign() with 0 -> +1 in two kernels; cached constants avoid per-call fills,
    # and no bool-mask setitem (nonzero + host sync on MPS)
    if torch.compiler.is_compiling() or type(x) not in (torch.Tensor, torch.nn.Parameter):
        return torch.where(
            x < 0,
            torch.tensor(-1.0, dtype=x.dtype, device=x.device),
            torch.tensor(1.0, dtype=x.dtype, device=x.device),
        )
    key = (x.dtype, x.device)
    consts = _SIGN_CONSTS.get(key)
    if consts is None:
        consts = _SIGN_CONSTS[key] = (torch.tensor(-1.0, dtype=x.dtype, device=x.device),
                                      torch.tensor(1.0, dtype=x.dtype, device=x.device))
    return torch.where(x < 0, consts[0], consts[1])


class _STEBinary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _binarize(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        deriv = ((x > -1) & (x < 1))
        grad_output = grad_output * deriv
        return grad_output


class _SmoothSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha=100):
        ctx.alpha = alpha
        ctx.save_for_backward(x)
        return _binarize(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        alpha = ctx.alpha
        grad_input = grad_output * alpha * (1 - torch.tanh(alpha * x)**2)
        return grad_input, None


STEBinary = _STEBinary.apply
SmoothSign = _SmoothSign.apply
