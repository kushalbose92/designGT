
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern1.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern1_er.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern2.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern2_er.txt


# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern3.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern3_er.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern4.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern4_er.txt


# =======================================

# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster1.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster1_er.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster2.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster2_er.txt


# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster3.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster3_er.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster4.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster4_er.txt

# ======================================= vanilla
# LapPE added to the input only (no ER bias, no lwi, no pe_out)
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern1_vanilla.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern2_vanilla.txt

# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern3_vanilla.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern4_vanilla.txt


# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster1_vanilla.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster2_vanilla.txt

# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster3_vanilla.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster4_vanilla.txt

# ======================================= pe_out
# LapPE added to the input AND, layer-normalized, to the output of every Transformer layer but the last (no ER bias, no lwi)
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern1_pe_out.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern2_pe_out.txt

# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern3_pe_out.txt
# python main_SBMs_node_classification.py --config 'PATTERN_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern4_pe_out.txt


# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster1_pe_out.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster2_pe_out.txt

# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster3_pe_out.txt
# python main_SBMs_node_classification.py --config 'CLUSTER_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster4_pe_out.txt


# #######################################################################
# Random-walk positional encodings (RWPE), same runs as the LapPE ones above
# Active runs: `sbatch job_sbms.sh` runs the uncommented 'python' lines (array task N = N-th line).
# The LapPE runs above are commented out; uncomment them (and comment these) to run LapPE.
# (configs/*_RWPE_*.json: lap_pos_enc false, rw_pos_enc true; --er is ignored for RWPE)
# #######################################################################

# ======================================= vanilla (RWPE)
# RWPE added to the input only (no lwi, no pe_out)
python main_SBMs_node_classification.py --config 'PATTERN_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern1_rwpe_vanilla.txt
python main_SBMs_node_classification.py --config 'PATTERN_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern2_rwpe_vanilla.txt

python main_SBMs_node_classification.py --config 'PATTERN_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern3_rwpe_vanilla.txt
python main_SBMs_node_classification.py --config 'PATTERN_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/PATTERN/pattern4_rwpe_vanilla.txt


python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster1_rwpe_vanilla.txt
python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster2_rwpe_vanilla.txt

python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster3_rwpe_vanilla.txt
python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CLUSTER/cluster4_rwpe_vanilla.txt

# ======================================= pe_out (RWPE)
# RWPE added to the input AND, layer-normalized, to the output of every Transformer layer but the last
python main_SBMs_node_classification.py --config 'PATTERN_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern1_rwpe_pe_out.txt
python main_SBMs_node_classification.py --config 'PATTERN_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern2_rwpe_pe_out.txt

python main_SBMs_node_classification.py --config 'PATTERN_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern3_rwpe_pe_out.txt
python main_SBMs_node_classification.py --config 'PATTERN_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/PATTERN/pattern4_rwpe_pe_out.txt


python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster1_rwpe_pe_out.txt
python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster2_rwpe_pe_out.txt

python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster3_rwpe_pe_out.txt
python main_SBMs_node_classification.py --config 'CLUSTER_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CLUSTER/cluster4_rwpe_pe_out.txt
