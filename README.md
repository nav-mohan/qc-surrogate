# run unit tests on I/O
python -m pytest -q tests/test_io.py
python tests/test_io.py /scratch/mohan227/prod/batch_100_1/mesh_00043 /scratch/mohan227/prod

# run unit test on cb_exact (exact evaluation of CB energy, stress) 
python -m pytest -q tests/test_cbexact.py
python tests/test_cbexact.py /scratch/mohan227/prod/Al-LEA.eam.alloy /scratch/mohan227/prod

# run unit-test on cb.py (the CB-MLP)
python -m pytest -q tests/
python tests/test_cb.py /scratch/mohan227/prod

# run unit-test on proprocessing step split.py
python -m pytest -q tests/
python tests/test_split.py /scratch/mohan227/prod/ef_data/split.json /scratch/mohan227/prod/batch_100_1 /scratch/mohan227/prod/batch_100_2
# or you could also use the symlink on `raw`
python tests/test_split.py /scratch/mohan227/prod/ef_data/split.json raw batch_100_1 batch_100_2

# perform pre-processing to split dataset into train,val,test 
python -m qcsurrogate.preprocess.split batch_100_1 batch_100_2 --out batch_200_preprocessed

# perform pre-processing to generate strain-bank 
python -m qcsurrogate.preprocess.strain_bank batch_200_preprocessed --jobs 16 --threshold 0.08

# perform diagnostics - does our earlier best model perform better on strain-bank strains compared to randomly-generated strains? -- yes it does
R=/scratch/mohan227/prod/runs
python -m qcsurrogate.eval.cb_random $R/s1loss/lam50/stage1/stage1.pt $R/s1loss/lam50/pretrain/stage1.pt \
    $R/cb3_wide2/stage1/stage1.pt $R/cb3_wide2/pretrain/stage1.pt $R/cb3_w256/pretrain/stage1.pt \
    $R/cb3_w256_wide2/pretrain/stage1.pt \
    $R/s1seed/lam50_p0_f0/stage1/stage1.pt $R/s1seed/lam50_p0_f1/stage1/stage1.pt $R/s1seed/lam50_p1_f1/stage1/stage1.pt \
    --plot-workers 8


# perform diagnostics - does QC3D labels equal cbexact labels (upto rounding errors)? -- yes it does
CUDA_VISIBLE_DEVICES=0 python -m qcsurrogate.diagnostic.qc3d_labels batch_200_preprocessed --every 10
