mkdir -p output/PASCALVOC output/COCO

# projected PE added once to the input node features
# [disabled] --lwi 'True'  : projected PE added to Q and K in every Transformer layer (layer-wise injection)

# python main_lrgb_node_classification.py --config 'PASCALVOC_LapPE_Hyperboloid_HGCN.json' --seed 41 | tee output/PASCALVOC/pascal1.txt
# [disabled lwi] python main_lrgb_node_classification.py --config 'PASCALVOC_LapPE_Hyperboloid_HGCN.json' --seed 41 --lwi 'True' | tee output/PASCALVOC/pascal1_lwi.txt



# ================


# python main_lrgb_node_classification.py --config 'COCO_LapPE_Hyperboloid_HGCN.json' --seed 41 | tee output/COCO/coco1.txt
# python main_lrgb_node_classification.py --config 'COCO_LapPE_Hyperboloid_HGCN.json' --seed 41 --lwi 'True' | tee output/COCO/coco1_lwi.txt


# #######################################################################
# Random-walk positional encodings (RWPE): projected RWPE added once to the input node features
# #######################################################################
python main_lrgb_node_classification.py --config 'PASCALVOC_RWPE_Hyperboloid_HGCN.json' --seed 41 | tee output/PASCALVOC/pascal1_RWPE.txt

# python main_lrgb_node_classification.py --config 'COCO_RWPE_Hyperboloid_HGCN.json' --seed 41 | tee output/COCO/coco1_RWPE.txt
