
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist1.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist1_er.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist2.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist2_er.txt


# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist3.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist3_er.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist4.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist4_er.txt


# =======================================

# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar1.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar1_er.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar2.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar2_er.txt


# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar3.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar3_er.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar4.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'True' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar4_er.txt

# ======================================= vanilla
# LapPE added to the input only (no ER bias, no lwi, no pe_out)
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist1_vanilla.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist2_vanilla.txt

# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist3_vanilla.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist4_vanilla.txt


# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar1_vanilla.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar2_vanilla.txt

# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar3_vanilla.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar4_vanilla.txt

# ======================================= pe_out
# LapPE added to the input AND, layer-normalized, to the output of every Transformer layer but the last (no ER bias, no lwi)
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist1_pe_out.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist2_pe_out.txt

# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist3_pe_out.txt
# python main_superpixels_graph_classification.py --config 'MNIST_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist4_pe_out.txt


# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar1_pe_out.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar2_pe_out.txt

# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar3_pe_out.txt
# python main_superpixels_graph_classification.py --config 'CIFAR_LapPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar4_pe_out.txt


# #######################################################################
# Random-walk positional encodings (RWPE), same runs as the LapPE ones above
# Active runs: `sbatch job_superpixels.sh` runs the uncommented 'python' lines (array task N = N-th line).
# The LapPE runs above are commented out; uncomment them (and comment these) to run LapPE.
# (configs/*_RWPE_*.json: lap_pos_enc false, rw_pos_enc true; --er is ignored for RWPE)
# #######################################################################

# ======================================= vanilla (RWPE)
# RWPE added to the input only (no lwi, no pe_out)
python main_superpixels_graph_classification.py --config 'MNIST_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist1_rwpe_vanilla.txt
python main_superpixels_graph_classification.py --config 'MNIST_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist2_rwpe_vanilla.txt

python main_superpixels_graph_classification.py --config 'MNIST_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist3_rwpe_vanilla.txt
python main_superpixels_graph_classification.py --config 'MNIST_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/MNIST/mnist4_rwpe_vanilla.txt


python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar1_rwpe_vanilla.txt
python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar2_rwpe_vanilla.txt

python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar3_rwpe_vanilla.txt
python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'False' | tee output/CIFAR/cifar4_rwpe_vanilla.txt

# ======================================= pe_out (RWPE)
# RWPE added to the input AND, layer-normalized, to the output of every Transformer layer but the last
python main_superpixels_graph_classification.py --config 'MNIST_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist1_rwpe_pe_out.txt
python main_superpixels_graph_classification.py --config 'MNIST_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist2_rwpe_pe_out.txt

python main_superpixels_graph_classification.py --config 'MNIST_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist3_rwpe_pe_out.txt
python main_superpixels_graph_classification.py --config 'MNIST_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/MNIST/mnist4_rwpe_pe_out.txt


python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_BN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar1_rwpe_pe_out.txt
python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_BN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar2_rwpe_pe_out.txt

python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_LN.json' --seed 41 --full_graph 'False' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar3_rwpe_pe_out.txt
python main_superpixels_graph_classification.py --config 'CIFAR_RWPE_LN.json' --seed 41 --full_graph 'True' --er 'False' --lwi 'False' --pe_out 'True' | tee output/CIFAR/cifar4_rwpe_pe_out.txt
