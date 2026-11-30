#!/usr/bin/env bash
set -euo pipefail
root=/srv/advanced-deep-learning
cd "$root"
exec > >(tee -a logs/install-system.log) 2>&1
export LC_ALL=C
printf 'Start UTC: %s\n' "$(date -u +%FT%TZ)"
dpkg-query -W -f='${binary:Package}\t${Version}\n' | sort > environment/dpkg-before.tsv
sudo -n apt-get update
packages=(git git-lfs curl wget rsync tmux htop nvtop build-essential ffmpeg unzip zip pandoc libreoffice-writer poppler-utils)
driver=("linux-modules-nvidia-580-server-$(uname -r)" nvidia-headless-no-dkms-580-server nvidia-utils-580-server)
: > environment/apt-requested.txt
for package in "${packages[@]}" "${driver[@]}"; do
  candidate="$(apt-cache policy "$package" | awk '/Candidate:/ && !seen++ {print $2}')"
  [[ -n "$candidate" && "$candidate" != '(none)' ]]
  printf '%s=%s\n' "$package" "$candidate" >> environment/apt-requested.txt
done
mapfile -t pinned < environment/apt-requested.txt
sudo -n apt-get -s --no-install-recommends install "${pinned[@]}" > logs/apt-simulation.log
if awk '/^Remv/ || /^Inst openssh-/ {print; bad=1} END {exit !bad}' logs/apt-simulation.log; then
  printf 'Package installation would remove a package or replace SSH.\n' >&2
  exit 1
fi
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -y --no-install-recommends install "${pinned[@]}"
dpkg-query -W -f='${binary:Package}\t${Version}\n' | sort > environment/dpkg-after.tsv
diff -u environment/dpkg-before.tsv environment/dpkg-after.tsv > environment/dpkg-changes.diff || [[ $? -eq 1 ]]
sudo -n modprobe nvidia
sudo -n modprobe nvidia_uvm
nvidia-smi
printf 'End UTC: %s\n' "$(date -u +%FT%TZ)"
