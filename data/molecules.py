import torch
from data.paths import dataset_path
import torch.nn.functional as F
import pickle
import torch.utils.data
import time
import os
import numpy as np

import csv

import dgl

from scipy import sparse as sp
import numpy as np
import networkx as nx
import hashlib
from tqdm import tqdm
from scipy.linalg import pinv
from utils.er_dgl import add_effective_resistance, full_graph_edges, full_graph_er



class MoleculeDGL(torch.utils.data.Dataset):
    def __init__(self, data_dir, split, num_graphs=None):
        self.data_dir = data_dir
        self.split = split
        self.num_graphs = num_graphs
        
        with open(data_dir + "/%s.pickle" % self.split,"rb") as f:
            self.data = pickle.load(f)

        if self.num_graphs in [10000, 1000]:
            # loading the sampled indices from file ./zinc_molecules/<split>.index
            with open(data_dir + "/%s.index" % self.split,"r") as f:
                data_idx = [list(map(int, idx)) for idx in csv.reader(f)]
                self.data = [ self.data[i] for i in data_idx[0] ]

            assert len(self.data)==num_graphs, "Sample num_graphs again; available idx: train/val/test => 10k/1k/1k"
        
        """
        data is a list of Molecule dict objects with following attributes
        
          molecule = data[idx]
        ; molecule['num_atom'] : nb of atoms, an integer (N)
        ; molecule['atom_type'] : tensor of size N, each element is an atom type, an integer between 0 and num_atom_type
        ; molecule['bond_type'] : tensor of size N x N, each element is a bond type, an integer between 0 and num_bond_type
        ; molecule['logP_SA_cycle_normalized'] : the chemical property to regress, a float variable
        """
        
        self.graph_lists = []
        self.graph_labels = []
        self.n_samples = len(self.data)
        self._prepare()
    
    def _prepare(self):
        print("preparing %d graphs for the %s set..." % (self.num_graphs, self.split.upper()))
        
        for molecule in self.data:
            node_features = molecule['atom_type'].long()
            
            adj = molecule['bond_type']
            edge_list = (adj != 0).nonzero()  # converting adj matrix to edge_list
            
            edge_idxs_in_adj = edge_list.split(1, dim=1)
            edge_features = adj[edge_idxs_in_adj].reshape(-1).long()
            
            # Create the DGL Graph
            g = dgl.DGLGraph()
            g.add_nodes(molecule['num_atom'])
            g.ndata['feat'] = node_features
            
            for src, dst in edge_list:
                g.add_edges(src.item(), dst.item())
            g.edata['feat'] = edge_features
            
            self.graph_lists.append(g)
            self.graph_labels.append(molecule['logP_SA_cycle_normalized'])
        
    def __len__(self):
        """Return the number of graphs in the dataset."""
        return self.n_samples

    def __getitem__(self, idx):
        """
            Get the idx^th sample.
            Parameters
            ---------
            idx : int
                The sample index.
            Returns
            -------
            (dgl.DGLGraph, int)
                DGLGraph with node feature stored in `feat` field
                And its label.
        """
        return self.graph_lists[idx], self.graph_labels[idx]
    
    
class MoleculeDatasetDGL(torch.utils.data.Dataset):
    def __init__(self, name='Zinc'):
        t0 = time.time()
        self.name = name
        
        self.num_atom_type = 28 # known meta-info about the zinc dataset; can be calculated as well
        self.num_bond_type = 4 # known meta-info about the zinc dataset; can be calculated as well
        
        data_dir='./data/molecules'
        
        if self.name == 'ZINC-full':
            data_dir='./data/molecules/zinc_full'
            self.train = MoleculeDGL(data_dir, 'train', num_graphs=220011)
            self.val = MoleculeDGL(data_dir, 'val', num_graphs=24445)
            self.test = MoleculeDGL(data_dir, 'test', num_graphs=5000)
        else:            
            self.train = MoleculeDGL(data_dir, 'train', num_graphs=10000)
            self.val = MoleculeDGL(data_dir, 'val', num_graphs=1000)
            self.test = MoleculeDGL(data_dir, 'test', num_graphs=1000)
        print("Time taken: {:.4f}s".format(time.time()-t0))
        


def self_loop(g):
    """
        Utility function only, to be used only when necessary as per user self_loop flag
        : Overwriting the function dgl.transform.add_self_loop() to not miss ndata['feat'] and edata['feat']
        
        
        This function is called inside a function in MoleculeDataset class.
    """
    new_g = dgl.DGLGraph()
    new_g.add_nodes(g.number_of_nodes())
    new_g.ndata['feat'] = g.ndata['feat']
    
    src, dst = g.all_edges(order="eid")
    src = dgl.backend.zerocopy_to_numpy(src)
    dst = dgl.backend.zerocopy_to_numpy(dst)
    non_self_edges_idx = src != dst
    nodes = np.arange(g.number_of_nodes())
    new_g.add_edges(src[non_self_edges_idx], dst[non_self_edges_idx])
    new_g.add_edges(nodes, nodes)
    
    # This new edata is not used since this function gets called only for GCN, GAT
    # However, we need this for the generic requirement of ndata and edata
    new_g.edata['feat'] = torch.zeros(new_g.number_of_edges())
    return new_g


def make_full_graph(g):
    """
        Converting the given graph to fully connected
        This function just makes full connections
        removes available edge features 
    """

    # all ordered pairs i != j (same set as nx.complete_graph, row-major order,
    # cached per node count; this order matches g.ndata['ER_full'])
    n = g.number_of_nodes()
    src, dst = full_graph_edges(n)
    full_g = dgl.graph((src, dst), num_nodes=n)
    full_g.ndata['feat'] = g.ndata['feat']
    full_g.edata['feat'] = torch.zeros(full_g.number_of_edges()).long()
    
    try:
        full_g.ndata['lap_pos_enc'] = g.ndata['lap_pos_enc']
    except:
        pass

    try:
        full_g.ndata['wl_pos_enc'] = g.ndata['wl_pos_enc']
    except:
        pass

    if 'rw_pos_enc' in g.ndata:
        full_g.ndata['rw_pos_enc'] = g.ndata['rw_pos_enc']    
    
    # effective resistance (of the ORIGINAL sparse graph) for every node pair,
    # precomputed by compute_effective_resistance(g, full_graph=True)
    er = full_graph_er(g)
    if er is not None:
        full_g.edata['ER'] = er

    return full_g



# def laplacian_positional_encoding(g, pos_enc_dim):
#     """
#         Graph positional encoding --- Laplacian eigenvectors
#     """

#     # Laplacian
#     # A = g.adjacency_matrix_scipy(return_edge_ids=False).astype(float)
#     A = g.adj_external(scipy_fmt="csr")
#     N = sp.diags(dgl.backend.asnumpy(g.in_degrees()).clip(1) ** -0.5, dtype=float)
#     L = sp.eye(g.number_of_nodes()) - N * A * N

#     # Eigenvectors with numpy
#     EigVal, EigVec = np.linalg.eig(L.toarray())
#     idx = EigVal.argsort() # increasing order
#     EigVal, EigVec = EigVal[idx], np.real(EigVec[:,idx])
#     g.ndata['lap_pos_enc'] = torch.from_numpy(EigVec[:,1:pos_enc_dim+1]).float() 
    
#     return g


def laplacian_positional_encoding(g, pos_enc_dim):
    """
        Graph positional encoding v/ Laplacian eigenvectors
    """

    # Laplacian
    n = g.number_of_nodes()
    # print("num nodes  ", n)
    # A = g.adjacency_matrix_scipy(return_edge_ids=False).astype(float)
    A = g.adj_external(scipy_fmt="csr")
    N = sp.diags(dgl.backend.asnumpy(g.in_degrees()).clip(1) ** -0.5, dtype=float)
    L = sp.eye(g.number_of_nodes()) - N * A * N

    # Eigenvectors with scipy
    #EigVal, EigVec = sp.linalg.eigs(L, k=pos_enc_dim+1, which='SR')
    # EigVal, EigVec = sp.linalg.eigs(L, k=pos_enc_dim+1, which='SR', tol=1e-2) # for 40 PEs
    # symmetric matrix -> eigh (orthonormal eigenvectors even for repeated eigenvalues)
    EigVal, EigVec = np.linalg.eigh(L.toarray())
    idx = EigVal.argsort() # increasing order
    EigVal, EigVec = np.real(EigVal[idx]), np.real(EigVec[:,idx])
    # print(np.round(EigVal, 4))
    # exit()
    # print("aaa  ", EigVec.shape, "    ", EigVal.shape)
    EigVec = torch.from_numpy(EigVec).to(dtype=torch.float32)
    EigVec = EigVec[:,1:pos_enc_dim+1]

    if n <= pos_enc_dim:
        g.ndata['lap_pos_enc'] = F.pad(EigVec, (0, pos_enc_dim - n + 1), value=float(0))
    else:
        g.ndata['lap_pos_enc'] = EigVec
    # print("3   ", g.ndata['lap_pos_enc'].shape)
    # exit()
    return g


# random walk positional encodings
def rand_walk_positional_encoding(g, pos_enc_dim):
    """
        Initializing positional encoding with RWPE
    """
    
    n = g.number_of_nodes()

    # Geometric diffusion features with Random Walk
    # A = g.adjacency_matrix(scipy_fmt="csr")
    A = g.adj_external(scipy_fmt="csr")
    Dinv = sp.diags(dgl.backend.asnumpy(g.in_degrees()).clip(1) ** -1.0, dtype=float) # D^-1
    RW = A * Dinv  
    M = RW
    
    # Iterate
    nb_pos_enc = pos_enc_dim
    PE = [torch.from_numpy(M.diagonal()).float()]
    M_power = M
    for _ in range(nb_pos_enc-1):
        M_power = M_power * M
        PE.append(torch.from_numpy(M_power.diagonal()).float())
    PE = torch.stack(PE,dim=-1)
    g.ndata['rw_pos_enc'] = PE  
    
    return g


def compute_effective_resistance(g, full_graph=False):
    """
    Effective resistance of g (combinatorial, = networkx.resistance_distance), computed
    from g's OWN adjacency, exactly (fast batched solve, see utils/effective_resistance.py):
        g.edata['ER']      : ER of every edge of g
        g.ndata['ER_full'] : (full_graph=True) ER of all node pairs, read by make_full_graph()
    Must be called on the ORIGINAL sparse graph, i.e. BEFORE _make_full_graph().
    Pairs in different components get R = n (finite).
    """
    return add_effective_resistance([g], full_graph)[0]



class MoleculeDataset(torch.utils.data.Dataset):

    def __init__(self, name):
        """
            Loading ZINC dataset
        """
        start = time.time()
        print("[I] Loading dataset %s..." % (name))
        self.name = name
        with open(dataset_path(name), "rb") as f:
            f = pickle.load(f)
            self.train = f[0]
            self.val = f[1]
            self.test = f[2]
            self.num_atom_type = f[3]
            self.num_bond_type = f[4]
        # print('train, test, val sizes :',len(self.train),len(self.test),len(self.val))
        # print(self.train[0])
        print("[I] Finished loading.")
        print("[I] Data load time: {:.4f}s".format(time.time()-start))


    # form a mini batch from a given list of samples = [(graph, label) pairs]
    def collate(self, samples):
        # The input samples is a list of pairs (graph, label).
        graphs, labels = map(list, zip(*samples))
        labels = torch.tensor(labels).unsqueeze(1)
        batched_graph = dgl.batch(graphs)       
        
        return batched_graph, labels
    
    
    def _add_self_loops(self):
        
        # function for adding self loops
        # this function will be called only if self_loop flag is True
            
        self.train.graph_lists = [self_loop(g) for g in self.train.graph_lists]
        self.val.graph_lists = [self_loop(g) for g in self.val.graph_lists]
        self.test.graph_lists = [self_loop(g) for g in self.test.graph_lists]

    def _make_full_graph(self):
        
        # function for converting graphs to full graphs
        # this function will be called only if full_graph flag is True
        self.train.graph_lists = [make_full_graph(g) for g in tqdm(self.train.graph_lists)]
        self.val.graph_lists = [make_full_graph(g) for g in tqdm(self.val.graph_lists)]
        self.test.graph_lists = [make_full_graph(g) for g in tqdm(self.test.graph_lists)]
    
    
    def _add_laplacian_positional_encodings(self, pos_enc_dim):
        
        # Graph positional encoding v/ Laplacian eigenvectors
        self.train.graph_lists = [laplacian_positional_encoding(g, pos_enc_dim) for g in tqdm(self.train.graph_lists)]
        self.val.graph_lists = [laplacian_positional_encoding(g, pos_enc_dim) for g in tqdm(self.val.graph_lists)]
        self.test.graph_lists = [laplacian_positional_encoding(g, pos_enc_dim) for g in tqdm(self.test.graph_lists)]
        

    def _add_rand_walk_positional_encodings(self, pos_enc_dim):
        
        # Graph positional encoding v/ Laplacian eigenvectors
        self.train.graph_lists = [rand_walk_positional_encoding(g, pos_enc_dim) for g in tqdm(self.train.graph_lists)]
        self.val.graph_lists = [rand_walk_positional_encoding(g, pos_enc_dim) for g in tqdm(self.val.graph_lists)]
        self.test.graph_lists = [rand_walk_positional_encoding(g, pos_enc_dim) for g in tqdm(self.test.graph_lists)]


    def _add_effective_resistance(self, full_graph=False):
        # one batched pass per split (graphs of equal size are solved together)
        self.train.graph_lists = add_effective_resistance(self.train.graph_lists, full_graph)
        self.val.graph_lists = add_effective_resistance(self.val.graph_lists, full_graph)
        self.test.graph_lists = add_effective_resistance(self.test.graph_lists, full_graph)


    # def _add_wl_positional_encodings(self):
        
    #     # WL positional encoding from Graph-Bert, Zhang et al 2020.
    #     self.train.graph_lists = [wl_positional_encoding(g) for g in self.train.graph_lists]
    #     self.val.graph_lists = [wl_positional_encoding(g) for g in self.val.graph_lists]
    #     self.test.graph_lists = [wl_positional_encoding(g) for g in self.test.graph_lists]


