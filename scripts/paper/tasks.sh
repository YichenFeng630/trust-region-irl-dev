# Task settings (data and env) of the paper runs, shared by all algorithms; sourced by scripts/sweep/disc_sweep.sh and
# scripts/paper/launch_paper_runs.sh, so the sweep and the paper runs use exactly the same settings (docs/paper_experiments.md, 2.3).
# task_env TASK -> env name; task_args TASK ALGO -> --algorithm.* (demos, absorbing states); task_envargs TASK -> --environment.*
ALGOS="airl_ppo.flax_full_jit trirl_ppo.flax_full_jit spirl.flax_full_jit"
algo_short() { case $1 in airl_ppo*) echo airl ;; trirl_ppo*) echo trirl ;; spirl*) echo spirl ;; esac; }
task_env()  { case $1 in pusht) echo pusht_mjx ;; pizza) echo pizza_dr_mjx ;; balance) echo balance_fr3_mjx ;; pusht_viperx) echo pusht_viperx ;; esac; }
task_args() { case $1 in   # task_args TASK ALGO
    pusht)   echo "--algorithm.data_path=../trirl_dataset/rl_expert/pusht_mtp_random_200_episodes.npz --algorithm.handle_absorbing_states=True" ;;
    pizza)   # absorbing states: SPIRL on (as all earlier pizza runs; on pizza nothing really ends, so on and off train identically), AIRL / TRIRL off (their discriminators read the flag, which only the demos' last steps carry)
             if [[ $2 == spirl* ]]; then abs=True; else abs=False; fi
             echo "--algorithm.data_path=../trirl_dataset/rl_expert/pizza_dr_demos_100_fixed_centre.npz --algorithm.handle_absorbing_states=$abs" ;;
    balance) echo "--algorithm.data_path=../trirl_dataset/rl_expert/balance_fr3_varied30s_300_hist.npz --algorithm.handle_absorbing_states=True" ;;
esac; }
task_envargs() { case $1 in balance) echo "--environment.lost_terminates=True" ;; *) echo "" ;; esac; }
task_gpu() { case $1 in pusht|pusht_viperx) echo rtx3090 ;; pizza|balance) echo a5000 ;; esac; }   # one GPU model per task (fair comparison; user 2026-11-29): every run of a task, incl. PushT retraining / transfer, and PushT retraining on the ViperX
