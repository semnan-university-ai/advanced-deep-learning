#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
exec > >(tee -a logs/fix-driver.log) 2>&1
export LC_ALL=C
packages=(linux-image-generic=7.0.0-43.43 linux-modules-nvidia-580-server-generic=7.0.0-43.43)
sudo -n apt-get -s --no-install-recommends install "${packages[@]}" > logs/fix-driver-simulation.log
if awk '/^Remv/ || /^Inst openssh-/ {print; bad=1} END {exit !bad}' logs/fix-driver-simulation.log; then
  printf 'Package installation would remove a package or replace SSH.\n' >&2
  exit 1
fi
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -y --no-install-recommends install "${packages[@]}"
printf '%s\n' "${packages[@]}" > environment/apt-driver-fix.txt
dpkg-query -W -f='${binary:Package}\t${Version}\n' | sort > environment/dpkg-after.tsv
diff -u environment/dpkg-before.tsv environment/dpkg-after.tsv > environment/dpkg-changes.diff || [[ $? -eq 1 ]]
kernel=7.0.0-43-generic
module="$(modinfo -k "$kernel" -F version nvidia)"
utils="$(dpkg-query -W -f='${Version}' nvidia-utils-580-server)"
printf 'Next kernel: %s. Driver module: %s. NVIDIA utilities: %s.\n' "$kernel" "$module" "$utils"
[[ "$utils" == "$module"-* ]]
test -s "/boot/vmlinuz-$kernel"
test -s "/boot/initrd.img-$kernel"
sudo -n sshd -t
systemctl is-enabled ssh.socket
systemctl is-active ssh.socket
cat /proc/sys/kernel/random/boot_id > environment/boot-id-before-driver-restart.txt
