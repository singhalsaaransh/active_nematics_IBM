#!/bin/bash

# configure up to 4 parameters (leave unused ones empty "")
L1="E"; F1="%02d"; V1="0"
L2="W"; F2="%02d"; V2="8"
L3="R"; F3="%02d"; V3="28"
L4="";  F4="";     V4=""

for P1 in ${V1:-_}; do
    for P2 in ${V2:-_}; do
        for P3 in ${V3:-_}; do
            for P4 in ${V4:-_}; do
                job=""
                [[ -n "$V1" ]] && export PRM1=$P1 && job+="${L1}$(printf "$F1" "$P1")"
                [[ -n "$V2" ]] && export PRM2=$P2 && job+="${L2}$(printf "$F2" "$P2")"
                [[ -n "$V3" ]] && export PRM3=$P3 && job+="${L3}$(printf "$F3" "$P3")"
                [[ -n "$V4" ]] && export PRM4=$P4 && job+="${L4}$(printf "$F4" "$P4")"
                sbatch -J "$job" --export=ALL 9_submit.sh
            done
        done
    done
done