#!/usr/bin/perl
# vmtrace.pl OUT [SECS=420] [INTERVAL=0.25]   (Studio-side, macOS)
# One line per sample: epoch_ms then the vm_stat counters that move when the OS faults / zero-fills / pages / compresses:
#   faults zerofill cow decomp comp pageins pageouts swapins swapouts | wired free comp_occupied file_backed anon   (the last five are page counts, 16 KiB pages)
# First line: "# start epoch_ms=<ms> local=<YYYY-MM-DD HH:MM:SS>" so the host's local-time log stamps can be mapped onto the epoch axis.
use strict; use warnings; use Time::HiRes qw(time sleep);
my ($out, $secs, $iv) = (shift, shift // 420, shift // 0.25);
open(my $fh, ">", $out) or die "open $out: $!";
select((select($fh), $| = 1)[0]);
my @t = localtime(time);
printf $fh "# start epoch_ms=%d local=%04d-%02d-%02d %02d:%02d:%02d\n", int(time * 1000), $t[5] + 1900, $t[4] + 1, $t[3], $t[2], $t[1], $t[0];
print $fh join(" ", qw(t_ms faults zerofill cow decomp comp pageins pageouts swapins swapouts wired free comp_occupied file_backed anon)), "\n";
my @keys = ("Translation faults", "Pages zero filled", "Pages copy-on-write", "Decompressions", "Compressions", "Pageins", "Pageouts", "Swapins", "Swapouts",
            "Pages wired down", "Pages free", "Pages occupied by compressor", "File-backed pages", "Anonymous pages");
my $end = time + $secs;
while (time < $end) {
    my %v;
    open(my $p, "-|", "vm_stat") or die "vm_stat: $!";
    while (<$p>) { if (/^"?([^":]+?)"?:\s+(\d+)\./) { $v{$1} = $2 } }
    close $p;
    print $fh join(" ", int(time * 1000), map { $v{$_} // 0 } @keys), "\n";
    sleep($iv);
}
