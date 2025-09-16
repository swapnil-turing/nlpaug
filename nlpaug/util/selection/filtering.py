try:
    import torch
    import torch.nn.functional as F
except ImportError:
    # No installation required if not using this function
    pass
import numpy as np


def filter_proba(data, p, replace=None, above=True):
    """

    :param numpy data: Input data
    :param float p: Probability for filtering (or be replaced)
    :param float replace: Default value is None. If value is provided, input data will be replaced by this value
        if data match criteria.
    :param bool above: If True is passed, only value larger than p will be kept (or not replaced)
    :return: numpy Filtered result
    """

    if replace:
        new_data = data.copy()
        if above:
            idxes = np.argwhere(data > p).flatten()
            replace_idxes = np.argwhere(data <= p).flatten()
        else:
            idxes = np.argwhere(data < p).flatten()
            replace_idxes = np.argwhere(data >= p).flatten()
        new_data[replace_idxes] = replace

        return new_data, idxes

    if above:
        idxes = np.argwhere(data >= p).flatten()
    else:
        idxes = np.argwhere(data <= p).flatten()

    return data[idxes], idxes


def filter_top_k(data, k, replace=None, ascending=False):
    """

    :param numpy/tensor data: Input data
    :param float k: Number of top element will be reserved (or not replaced)
    :param float replace: Default value is None. If value is provided, input data will be replaced by this value
        if data match criteria.
    :param bool ascending: Return ascending order or descending order. Sorting will be executed if replace is None.
    :return: numpy/tensor Filtered result
    """
    if isinstance(data, np.ndarray):
        return filter_top_k_numpy(data, k, replace, ascending)
    if isinstance(data, torch.Tensor):
        return filter_top_k_pytorch(data, k, replace, ascending)
    raise ValueError("Only support numpy or pytorch's tensor while {} is provided".format(type(data)))


def filter_top_k_numpy(data, k, replace=None, ascending=False):
    idxes = np.argpartition(data, -k)[-k:]

    if replace:
        replace_idxes = np.argpartition(data, len(data)-k)[:len(data)-k]
        _data = data.copy()
        _data[replace_idxes] = replace
        return _data, idxes

    if not ascending:
        idxes = idxes[::-1]

    return data[tuple([idxes])], idxes


def filter_top_k_pytorch(data, k, replace=None, ascending=False):
    _data = data.clone()

    filtered_data, idxes = torch.topk(_data, k)

    if replace:
        _data[_data < filtered_data[-1]] = replace
        return _data, idxes

    if ascending:
        return torch.flip(filtered_data, (0, )), torch.flip(idxes, (0, ))
    else:
        return filtered_data, idxes


# Source: http://arxiv.org/abs/1904.09751
def nucleus_sampling(data, p, replace=0, ascending=False, above=True):
    """

    :param tensor data: Input data
    :param float p: Probability for filtering (or be replaced)
    :param float replace: Default value is 0. If value is provided, input data will be replaced by this value
        if data match criteria.
    :param bool ascending: Return ascending order or descending order. Sorting will be executed if replace is None.
    :param bool above: If True is passed, only value smaller than p will be kept (or not replaced)
    :return: tensor Filtered result
    """
    sorted_data, sorted_indices = torch.sort(data, descending=not ascending)
    cum_probas = torch.cumsum(F.softmax(sorted_data, dim=-1), dim=-1)

    if replace is None:
        if above:
            replace_idxes = cum_probas < p
        else:
            replace_idxes = cum_probas > p
        idxes = sorted_indices[replace_idxes]
    else:
        if above:
            replace_idxes = cum_probas > p
        else:
            replace_idxes = cum_probas < p
        idxes = sorted_indices[~replace_idxes]
    if replace is None:
        sorted_data = sorted_data[replace_idxes]
    else:
        sorted_data[replace_idxes] = replace

    return sorted_data, idxes


def temperature_sampling(data, temperature=1.0, replace=0, ascending=False):
    """
    Apply temperature sampling to input data. Higher temperatures lead to more randomness,
    while lower temperatures make the distribution sharper.

    :param numpy/tensor data: Input data (logits or unnormalized scores)
    :param float temperature: Temperature parameter. Default is 1.0 (no change).
        Values > 1.0 increase randomness, values < 1.0 decrease randomness.
    :param float replace: Default value is 0. If value is provided, input data will be replaced by this value
        if data does not meet the temperature criteria.
    :param bool ascending: Return ascending order or descending order.
    :return: numpy/tensor Filtered result with temperature applied
    """
    if isinstance(data, np.ndarray):
        return temperature_sampling_numpy(data, temperature, replace, ascending)
    if isinstance(data, torch.Tensor):
        return temperature_sampling_pytorch(data, temperature, replace, ascending)
    raise ValueError("Only support numpy or pytorch's tensor while {} is provided".format(type(data)))


def temperature_sampling_numpy(data, temperature=1.0, replace=0, ascending=False):
    """
    Apply temperature sampling to numpy array data.

    :param numpy data: Input data (logits or unnormalized scores)
    :param float temperature: Temperature parameter. Default is 1.0 (no change).
    :param float replace: Default value is 0. If value is provided, input data will be replaced by this value
        if data does not meet the temperature criteria.
    :param bool ascending: Return ascending order or descending order.
    :return: numpy Filtered result with temperature applied
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive, got {}".format(temperature))

    # Apply temperature scaling to logits
    scaled_data = data / temperature

    # Convert to probabilities using softmax
    exp_data = np.exp(scaled_data - np.max(scaled_data))  # Numerical stability
    probabilities = exp_data / np.sum(exp_data)

    # Sort data and probabilities
    sort_order = np.argsort(probabilities)
    if not ascending:
        sort_order = sort_order[::-1]

    sorted_probs = probabilities[sort_order]
    sorted_data = data[sort_order]
    sorted_indices = sort_order

    if replace is not None:
        # Replace low probability values
        # Use a threshold based on the temperature (lower temp = stricter threshold)
        threshold = 0.01 * temperature  # Adaptive threshold based on temperature
        replace_mask = sorted_probs < threshold
        sorted_data[replace_mask] = replace

        # Return indices of non-replaced values
        valid_indices = sorted_indices[~replace_mask]
        return sorted_data, valid_indices

    return sorted_data, sorted_indices


def temperature_sampling_pytorch(data, temperature=1.0, replace=0, ascending=False):
    """
    Apply temperature sampling to PyTorch tensor data.

    :param tensor data: Input data (logits or unnormalized scores)
    :param float temperature: Temperature parameter. Default is 1.0 (no change).
    :param float replace: Default value is 0. If value is provided, input data will be replaced by this value
        if data does not meet the temperature criteria.
    :param bool ascending: Return ascending order or descending order.
    :return: tensor Filtered result with temperature applied
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive, got {}".format(temperature))

    # Apply temperature scaling to logits
    scaled_data = data / temperature

    # Convert to probabilities using softmax
    probabilities = F.softmax(scaled_data, dim=-1)

    # Sort data and probabilities
    sorted_probs, sorted_indices = torch.sort(probabilities, descending=not ascending)
    sorted_data = data[sorted_indices]

    if replace is not None:
        # Replace low probability values
        # Use a threshold based on the temperature (lower temp = stricter threshold)
        threshold = 0.01 * temperature  # Adaptive threshold based on temperature
        replace_mask = sorted_probs < threshold
        sorted_data[replace_mask] = replace

        # Return indices of non-replaced values
        valid_indices = sorted_indices[~replace_mask]
        return sorted_data, valid_indices

    return sorted_data, sorted_indices
