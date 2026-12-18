basedir="./test/"
detector="DeCue"
mkdir -p $basedir

python test.py \
    --test_data_path "PATH/TO/TEST/DATA" \
    --pretrained_path "./weights/DeCue.pth" \
    --out_dir $basedir \
> $basedir/$detector.log 2>&1 &