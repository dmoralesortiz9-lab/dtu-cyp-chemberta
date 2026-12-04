# Sourced by the Part 3 submission scripts on the HPC login node.
# Prepare the standard splits once from the repository root: bsub < prepare_data.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs
batch=$(date -u +%Y%m%dT%H%M%SZ)

# Submit one validation-only Atom-JEPA job for each of the five paired seeds.
submit_seeds() {
    local experiment=$1 task=$2 variant=$3
    shift 3
    local seed out
    for seed in 42 43 44 45 46; do
        out="runs/$task/atom_jepa/${experiment%%.*}/$batch/$variant/seed_$seed"
        bsub -J "${experiment}_${task}_${variant}_${seed}" \
            -env "MODEL=atom_jepa,TASK=$task,OVERRIDES=$* seed=$seed skip_test=true hydra.run.dir=$out" \
            < finetune.sh
    done
}
