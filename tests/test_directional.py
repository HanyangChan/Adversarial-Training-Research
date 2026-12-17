import torch

from tdat.directional import add_predictions, margin_loss, select_pair
from tdat.select_direction import split_unused


def test_direction_and_reverse_gradients():
    logits = torch.zeros(2, 10, requires_grad=True)
    labels = torch.tensor([3, 5])
    for source, rival, row in ((3, 5, 0), (5, 3, 1)):
        loss = margin_loss(logits, labels, dict(source=source, rival=rival, margin=1.))
        grad, = torch.autograd.grad(loss, logits)
        assert loss == 0.5 and grad[row, source] == -0.5 and grad[row, rival] == 0.5
        assert grad.count_nonzero() == 2


def test_split_and_normalized_selection():
    fitted = list(range(0, 50, 5))
    a, b = split_unused(torch.arange(10).repeat_interleave(5), fitted, 2, 7)
    assert len(set(fitted + a + b)) == 50
    matrix = torch.eye(10, dtype=torch.long)
    add_predictions(matrix, torch.tensor([2, 2, 4]), torch.tensor([4, 4, 2]))
    assert select_pair(matrix) == (2, 4)
