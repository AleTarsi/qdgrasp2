"""Row-wise helpers on integer tensors (unique values per row). Quaternion functions live in qdgrasp2.quaternions."""
import torch


def set_of_unique_per_row(t, pad_value=9999):
    
    # torch.unique does not work when the dim=1 is passed.
    sorted_t, _ = torch.sort(t, dim=1)
    
    if t.ndim == 1:
        sorted_t = sorted_t.unsqueeze(0)  # Add a batch dimension for consistency
        
    # mark where each element differs from the previous one in its row
    diff = torch.ones_like(sorted_t, dtype=torch.bool)
    diff[:, 1:] = sorted_t[:, 1:] != sorted_t[:, :-1]
    
    # replace duplicates with pad_value, then push them to the end
    # remove -1 values
    # Return set of unique values in each row, ignoring pad_value
    mask = diff & (sorted_t != pad_value) & (sorted_t != -1)
    
    # Return set of unique values in each row, ignoring pad_value
    unique_values = torch.where(mask, sorted_t, torch.full_like(sorted_t, pad_value))
    
    # Order
    unique_values, _ = torch.sort(unique_values, dim=1)
    
    return unique_values

def count_unique_per_row(t, range_values):
    if -1 in range_values or 9999 in range_values:
        raise ValueError("range_values should not contain -1, as it is used as a padding value.")
    values_in_range = torch.isin(t, range_values)
    unique_counts = torch.sum(values_in_range, dim=1)

    return unique_counts