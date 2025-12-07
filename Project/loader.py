import pandas as pd
import numpy as np
import torch
from torch_geometric.utils import dense_to_sparse
from torch_geometric_temporal.signal import StaticGraphTemporalSignalBatch

def load_adj_matrix():
    adj_data = pd.read_csv("data/distanceNodes.txt", delimiter="\t", encoding='utf-8')
    adj_data['Distance_KM'] = adj_data['NEAR_DIST'] / 1000
    remap = {i: v for i, v in enumerate([141, 143, 195, 181, 5, 88, 138, 254, 142, 113, 192, 243,
                                         78, 92, 177, 126, 228, 47, 220, 72, 281, 323, 217, 296])}
    adj_data[['IN_FID', 'NEAR_FID']] = adj_data[['IN_FID', 'NEAR_FID']].replace(remap)
    am = pd.DataFrame(np.zeros((24, 24)))
    am.rename(columns=remap, index=remap, inplace=True)
    for i in adj_data.IN_FID.unique():
        for j in adj_data.NEAR_FID.unique():
            if i != j:
                dist = adj_data[(adj_data['IN_FID'] == i) & (adj_data['NEAR_FID'] == j)]['Distance_KM']
                if not dist.empty:
                    am.at[i, j] = 1 / dist.values[0]
    adj = am.sort_index(axis=1).sort_index()
    return torch.tensor(adj.values, dtype=torch.float32)

def normalize(data):
    means = np.mean(data, axis=(0, 2))
    stds = np.std(data, axis=(0, 2))
    norm = (data - means.reshape(1, -1, 1)) / stds.reshape(1, -1, 1)
    return norm, means, stds

def reverse_zscore(array, mean, std):
    return array * std + mean

class MadridDatasetLoader:
    def __init__(self, data, edges, edge_weights, batch=64):
        self.data = data
        self.edges = edges
        self.edge_weights = edge_weights
        self.batch = batch

    def _generate_task(self, in_steps=12, out_steps=12):
        indices = [(i, i + in_steps + out_steps) for i in range(self.data.shape[2] - (in_steps + out_steps) + 1)]
        features, targets = [], []
        for i, j in indices:
            features.append(self.data[:, :, i:i+in_steps].numpy())
            targets.append(self.data[:, 0, i+in_steps:j].numpy())
        self.features = features
        self.targets = targets

    def get_dataset(self, in_steps=12, out_steps=12):
        self._generate_task(in_steps, out_steps)
        return StaticGraphTemporalSignalBatch(
            self.edges, self.edge_weights, self.features, self.targets, self.batch
        )

def load_test_data():
    df = pd.read_csv("data/Mad_Station_2022.csv").drop("windDir", axis=1)
    data = df.to_numpy().reshape(-1, 24, 18).transpose(1, 2, 0).astype(np.float32)
    norm, means, stds = normalize(data)
    adj = load_adj_matrix()
    edges, weights = dense_to_sparse(adj)
    loader = MadridDatasetLoader(torch.tensor(norm), edges.numpy(), weights.numpy())
    dataset = loader.get_dataset()
    return dataset, means[0], stds[0]
