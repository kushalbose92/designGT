
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc1.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc1_er.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc2.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc2_er.txt


# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc3.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc3_er.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc4.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc4_er.txt


# =======================================

# ======================================= vanilla
# LapPE added to the input only (no ER bias, no lwi, no pe_out)
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc1_vanilla.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc2_vanilla.txt

# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc3_vanilla.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc4_vanilla.txt

# ======================================= pe_out
# LapPE added to the input AND, layer-normalized, to the output of every Transformer layer but the last (no ER bias, no lwi)
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc1_pe_out.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc2_pe_out.txt

# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc3_pe_out.txt
# python main_molecules_graph_regression.py --config 'ZINC_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc4_pe_out.txt


# #######################################################################
# Random-walk positional encodings (RWPE), same runs as the LapPE ones above
# Active runs: `sbatch job_zinc.sh` runs the uncommented 'python' lines (array task N = N-th line).
# The LapPE runs above are commented out; uncomment them (and comment these) to run LapPE.
# (configs/*_RWPE_*.json: lap_pos_enc false, rw_pos_enc true; --er is ignored for RWPE)
# #######################################################################

# ======================================= vanilla (RWPE)
# RWPE added to the input only (no lwi, no pe_out)
python main_molecules_graph_regression.py --config 'ZINC_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc1_rwpe_vanilla.txt
python main_molecules_graph_regression.py --config 'ZINC_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc2_rwpe_vanilla.txt

python main_molecules_graph_regression.py --config 'ZINC_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc3_rwpe_vanilla.txt
python main_molecules_graph_regression.py --config 'ZINC_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/ZINC/zinc4_rwpe_vanilla.txt

# ======================================= pe_out (RWPE)
# RWPE added to the input AND, layer-normalized, to the output of every Transformer layer but the last
python main_molecules_graph_regression.py --config 'ZINC_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc1_rwpe_pe_out.txt
python main_molecules_graph_regression.py --config 'ZINC_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc2_rwpe_pe_out.txt

python main_molecules_graph_regression.py --config 'ZINC_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc3_rwpe_pe_out.txt
python main_molecules_graph_regression.py --config 'ZINC_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/ZINC/zinc4_rwpe_pe_out.txt
