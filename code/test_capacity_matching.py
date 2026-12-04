from capacity_matching import choose_parameter_matched_hidden_dim


class Parameter:
    def __init__(self, n):
        self.n = n
        self.requires_grad = True

    def numel(self):
        return self.n


class Model:
    def __init__(self, n):
        self.n = n

    def parameters(self):
        return [Parameter(self.n)]


def test_selects_closest_parameter_budget():
    result = choose_parameter_matched_hidden_dim(Model(100), lambda h: Model(9 * h), [4, 8, 12])
    assert result.selected_hidden_dim == 12
    assert result.baseline_parameters == 108
    assert result.reference_parameters == 100
    assert result.relative_gap == .08
