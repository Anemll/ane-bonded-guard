#!/bin/zsh
# Install the boot-time runner of an unattended fresh-boot test series. Run with sudo from your account, after
# planning the series as yourself:
#   python3 tools/boot_test.py install --daemon --plan guard,control,... --cmd '<workload>' [--require /Volumes/X]
#   sudo zsh tools/boot_series_install.sh
#   sudo shutdown -r now        # the first reboot; the runner reboots into each following test
# Installs /usr/local/libexec/anemll-ane-boot-test.sh (root:wheel 755, from tools/boot_series_daemon.sh) and the
# LaunchDaemon /Library/LaunchDaemons/com.anemll.ane-bonded-guard.boottest.plist (root:wheel 644, loads at the next
# boot, not now), and turns on AutomountDisksWithoutUserLogin so external volumes mount before anyone logs in (the
# previous value is restored when the series ends or by tools/boot_series_uninstall.sh). Needs FileVault off: with
# FileVault on, a boot stops at the unlock screen until someone types the password.
set -eu
[ "$(id -u)" = 0 ] || { echo "run with sudo: sudo zsh $0"; exit 1; }
U=${SUDO_USER:-}
[ -n "$U" ] && [ "$U" != root ] || { echo "run with sudo from your own account (SUDO_USER is empty)"; exit 1; }
UID_=$(id -u "$U")
HERE=${0:A:h}
BT=$HERE/boot_test.py
ST="/Users/$U/Library/Application Support/ane-bonded-guard"
[ -f "$ST/boot_plan.json" ] || { echo "no plan yet: as $U run python3 $BT install --daemon --plan ... --cmd ..."; exit 1; }
fdesetup status | grep -q "FileVault is Off" || { echo "FileVault is on: an unattended boot would stop at the unlock screen"; exit 1; }
LIBEXEC=/usr/local/libexec
W=$LIBEXEC/anemll-ane-boot-test.sh
P=/Library/LaunchDaemons/com.anemll.ane-bonded-guard.boottest.plist
mkdir -p $LIBEXEC
sed -e "s|__USER__|$U|" -e "s|__UID__|$UID_|" -e "s|__BOOT_TEST__|'$BT'|" "$HERE/boot_series_daemon.sh" > $W
chown root:wheel $W
chmod 755 $W
if [ ! -f $LIBEXEC/anemll-ane-boot-test.automount-prev ]; then
  defaults read /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin 2>/dev/null \
    > $LIBEXEC/anemll-ane-boot-test.automount-prev || echo unset > $LIBEXEC/anemll-ane-boot-test.automount-prev
fi
defaults write /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin -bool true
cat > $P <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.anemll.ane-bonded-guard.boottest</string>
  <key>ProgramArguments</key><array><string>/bin/zsh</string><string>$W</string></array>
  <key>RunAtLoad</key><true/>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>/Library/Logs/anemll-ane-boot-test.log</string>
  <key>StandardErrorPath</key><string>/Library/Logs/anemll-ane-boot-test.log</string>
</dict>
</plist>
EOF
chown root:wheel $P
chmod 644 $P
plutil -lint $P >/dev/null
rm -f "$ST/STOP"
echo "installed: $W and $P (loads at the next boot)"
echo "external volumes now mount before login (restored when the series ends)"
echo "start the series with one reboot: sudo shutdown -r now"
echo "watch: tail -f /Library/Logs/anemll-ane-boot-test.log   stop: touch '$ST/STOP'   results: python3 $BT report"
