import torch 

def mixup_data_euc_avg(x, W, labels, bank=None, samples_per_class=1, anchor_policy="all"):
    batch_size = x.size()[0]
    labelmix = torch.zeros(batch_size, dtype=torch.int64) 
    index = []
    w_mix = torch.zeros(W.size(0), batch_size) 
    y_mix = torch.zeros(batch_size, dtype=torch.int64) 
    set_label = list(set(labels.cpu().detach().numpy()))
    weight_vectors = [W[:, speaker] for speaker in set_label]
    dic_spk = {}
    distances = {}
    for single_spk in set_label:
        distances = [torch.dist(W[:, single_spk], W[:,speaker]) for speaker in set_label if single_spk != speaker]
        closest_neighbor_index = torch.argmin(torch.tensor(distances))
        closest_speaker = set_label[closest_neighbor_index]            
        if single_spk == closest_speaker.item():
            sorted_distances, sorted_indices = torch.sort(torch.tensor(distances))
            # Get the second minimum distance and its corresponding speaker
            second_min_distance = sorted_distances[1]
            second_closest_neighbor_index = sorted_indices[1]
            second_closest_speaker = set_label[second_closest_neighbor_index]
            dic_spk[single_spk] = second_closest_speaker.item()
        else:
            dic_spk[single_spk] = closest_speaker.item()
    lst_labels = labels.tolist()
    newlabel = {}
    labelid = 0
    for i in range(batch_size):
        l1 = labels[i].item()
        l2 = dic_spk[l1] 
        dictidx = int(str(int(l1)) + str(int(l2)))
        if dictidx not in newlabel:
            newlabel[dictidx] = labelid
            w_mix[:,labelid] = (W[:, l1] + W[:, l2])/2
            labelid = labelid + 1
        else:
            w_mix[:,newlabel[dictidx]] = (W[:, l1] + W[:, l2])/2
        y_mix[i] = newlabel[dictidx]
        index.append(lst_labels.index(l2))
    x_mix = 0.5*(x + x[index,:])
    if anchor_policy == "first_per_speaker":
        # Control arm: keep only each speaker's first anchor, so every synthetic
        # class has one sample even when a batch holds several utterances per speaker.
        keep = [i for i in range(batch_size) if lst_labels.index(lst_labels[i]) == i]
        x_mix, y_mix = x_mix[keep], y_mix[keep]
    elif anchor_policy != "all":
        raise ValueError(f"Unknown anchor_policy {anchor_policy!r}")
    if samples_per_class > 1 and bank is not None:
        # More samples per synthetic class: also mix each anchor with up to
        # samples_per_class - 1 stored (detached) embeddings of its partner.
        extra_x, extra_y = [], []
        for i in range(batch_size):
            l2 = dic_spk[labels[i].item()]
            for stored in list(bank.get(l2, ()))[-(samples_per_class - 1):]:
                extra_x.append(0.5 * (x[i] + stored.to(device=x.device, dtype=x.dtype)))
                extra_y.append(y_mix[i])
        if extra_x:
            x_mix = torch.cat([x_mix, torch.stack(extra_x)], dim=0)
            y_mix = torch.cat([y_mix, torch.stack(extra_y)], dim=0)

    x_combined = x_mix
    w_combined = w_mix[:, 0:labelid].to(x.device)
    y_combined = y_mix.to(x.device)
    return x_combined, y_combined , w_combined

