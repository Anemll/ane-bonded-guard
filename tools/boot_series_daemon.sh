#!/bin/zsh
# Boot-time runner of an unattended fresh-boot test series (template; tools/boot_series_install.sh fills the
# placeholders and installs it root-owned as /usr/local/libexec/anemll-ane-boot-test.sh, started at every boot by the
# LaunchDaemon com.anemll.ane-bonded-guard.boottest).
#
# 1. Runs `boot_test.py next` as the user (their launchd domain, their HOME): the next planned test, once per boot.
# 2. Reboots into the following test only if that test's verdict for THIS boot is PASS or INCONCLUSIVE, tests remain,
#    nobody is logged in (console or ssh) and there is no STOP file, after a 60 s grace period. Any other outcome
#    (FAIL, ERROR, no status for this boot) writes the STOP file and leaves the Mac as it is.
# 3. When the plan is done, removes itself and restores the external-disk automount setting.
U=__USER__
UID_=__UID__
BT=__BOOT_TEST__
ST="/Users/$U/Library/Application Support/ane-bonded-guard"
LIBEXEC=/usr/local/libexec
PLIST=/Library/LaunchDaemons/com.anemll.ane-bonded-guard.boottest.plist
LOG=/Library/Logs/anemll-ane-boot-test.log
log() { print -r -- "$(date '+%F %T') $*" >> $LOG }

uninstall_runner() {
  local prev
  prev=$(cat $LIBEXEC/anemll-ane-boot-test.automount-prev 2>/dev/null)
  case "$prev" in
    1) ;;  # it was already on
    0) defaults write /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin -bool false ;;
    *) defaults delete /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin 2>/dev/null ;;
  esac
  rm -f $PLIST $LIBEXEC/anemll-ane-boot-test.automount-prev $LIBEXEC/anemll-ane-boot-test.sh
  log "series finished: boot-time runner removed, disk automount setting restored ($prev)"
}

halt() {
  touch "$ST/STOP"; chown $U "$ST/STOP"
  log "HALT: $*. No reboot. Results: python3 ${BT} report; resume: rm '$ST/STOP' and reboot"
  exit 0
}

BID=$(sysctl -n kern.bootsessionuuid | tr a-f A-F)
[ -f "$ST/STOP" ] && { log "boot ${BID[1,8]}: STOP file present, nothing to do"; exit 0; }
[ -f "$ST/boot_plan.json" ] || { uninstall_runner; exit 0; }

log "boot ${BID[1,8]}: running the next planned test as $U"
launchctl asuser $UID_ sudo -u $U -H /usr/bin/env PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin \
  /usr/bin/python3 "$BT" next >> $LOG 2>&1
rc=$?
sb=$(plutil -extract boot_id raw -o - "$ST/status.json" 2>/dev/null)
verdict=$(plutil -extract verdict raw -o - "$ST/status.json" 2>/dev/null)
left=$(plutil -extract remaining raw -o - "$ST/status.json" 2>/dev/null)
log "test exit $rc, verdict '${verdict:-none}', tests left ${left:-?}"
[ "$sb" = "$BID" ] || halt "no status written for this boot (the test did not run)"
case "$verdict" in
  DONE) uninstall_runner; exit 0 ;;
  PASS|INCONCLUSIVE*) ;;
  *) halt "verdict '${verdict:-none}'" ;;
esac
[[ "$left" == <-> ]] && (( left > 0 )) || { [ -f "$ST/boot_plan.json" ] || uninstall_runner; exit 0; }

for pass in 1 2; do
  console=$(stat -f %Su /dev/console)
  others=$(who | grep -v -c ' console ')
  [ "$console" = root ] && [ "$others" = 0 ] || {
    log "someone is logged in (console: $console, other sessions: $others): not rebooting; reboot by hand to continue"
    exit 0; }
  [ -f "$ST/STOP" ] && { log "STOP file present: not rebooting"; exit 0; }
  if [ $pass = 1 ]; then log "rebooting in 60 s for the next test (cancel: touch '$ST/STOP')"; sleep 60; fi
done
log "rebooting for the next test"
/sbin/shutdown -r now
