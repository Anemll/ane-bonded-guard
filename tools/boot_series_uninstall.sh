#!/bin/zsh
# Remove the boot-time runner of an unattended fresh-boot test series before it finishes on its own:
#   sudo zsh tools/boot_series_uninstall.sh
# Removes the LaunchDaemon and /usr/local/libexec/anemll-ane-boot-test.sh, restores the external-disk automount
# setting, and removes the plan and the STOP file. Results (~/Library/Logs/ane-bonded-guard) are kept.
set -u
[ "$(id -u)" = 0 ] || { echo "run with sudo: sudo zsh $0"; exit 1; }
U=${SUDO_USER:-}
LIBEXEC=/usr/local/libexec
P=/Library/LaunchDaemons/com.anemll.ane-bonded-guard.boottest.plist
launchctl bootout system/com.anemll.ane-bonded-guard.boottest 2>/dev/null
prev=$(cat $LIBEXEC/anemll-ane-boot-test.automount-prev 2>/dev/null)
case "$prev" in
  1) ;;
  0) defaults write /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin -bool false ;;
  unset) defaults delete /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin 2>/dev/null ;;
  *) echo "automount setting left as is (no saved previous value)" ;;
esac
rm -f $P $LIBEXEC/anemll-ane-boot-test.sh $LIBEXEC/anemll-ane-boot-test.automount-prev
if [ -n "$U" ] && [ "$U" != root ]; then
  ST="/Users/$U/Library/Application Support/ane-bonded-guard"
  rm -f "$ST/boot_plan.json" "$ST/STOP" "$ST/status.json"
fi
echo "boot-time runner removed; automount setting restored (${prev:-unknown}); results kept"
