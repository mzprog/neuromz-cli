# ctrl_c_windows.ps1 -Exe NEUROMZ.EXE [-Server NEUROMZ-SERVER.EXE]: the Ctrl-C checks that need a Windows console.
#
# Git Bash's kill and timeout do not reach a native Windows program as a console Ctrl-C, so cli_smoke.sh skips
# these on Windows. Here each run of the program gets a (hidden) console of its own, its output goes to files,
# and a helper attached to that console sends it a Ctrl-C (GenerateConsoleCtrlEvent), as a key press would.
#
#   1. show importance: keeps the groups finished by then and prints their ranking, exit 0; before a whole group
#      has finished, exit 1
#   2. train on this computer: stops after the batch running, saves the model as it is to -o FILE and says so in
#      one line, exit 0; the file loads, and the model it was given is unchanged
#   3. train on this computer, Ctrl-C twice during one long batch: the second ends the program at once (exit
#      0xC000013A, the console's Ctrl-C) and nothing is saved
#   4. train in the shell (its commands from a file): stops after the batch, keeps the model as it is in the session,
#      says so in one line and goes on with the next command (`save FILE`)
#   5. with -Server: `jobs wait` on a running training job detaches (exit 130) and says how to follow it again;
#      the job goes on
#
# Everything is in a folder of its own under %TEMP% (client config, settings, data, the test server's state),
# removed at the end. Exit 0: every check passed.
param([string]$Exe, [string]$Server = '', [int]$SendCtrlC = 0, [int]$Times = 1)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class NmzConsole {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct STARTUPINFO {
        public int cb; public string lpReserved, lpDesktop, lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2; public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }
    [StructLayout(LayoutKind.Sequential)] public struct PROCESS_INFORMATION { public IntPtr hProcess, hThread; public int dwProcessId, dwThreadId; }
    [StructLayout(LayoutKind.Sequential)] public struct SECURITY_ATTRIBUTES { public int nLength; public IntPtr lpSecurityDescriptor; public int bInheritHandle; }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateProcessW(string app, StringBuilder cmd, IntPtr pa, IntPtr ta, bool inherit, uint flags,
                                      IntPtr env, string dir, ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr CreateFileW(string name, uint access, uint share, ref SECURITY_ATTRIBUTES sa, uint disp, uint flags, IntPtr tmpl);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")] static extern bool FreeConsole();
    [DllImport("kernel32.dll")] static extern bool AttachConsole(int pid);
    [DllImport("kernel32.dll")] static extern bool SetConsoleCtrlHandler(IntPtr h, bool add);
    [DllImport("kernel32.dll")] static extern bool GenerateConsoleCtrlEvent(uint ev, uint group);
    static IntPtr Open(string path, bool write) {
        SECURITY_ATTRIBUTES sa = new SECURITY_ATTRIBUTES();
        sa.nLength = Marshal.SizeOf(sa); sa.bInheritHandle = 1;
        return CreateFileW(path, write ? 0x40000000u : 0x80000000u, 3, ref sa, write ? 2u : 3u, 0x80, IntPtr.Zero);
    }
    // the command line in a new, hidden console; standard input from inFile (NUL: none), output and errors to the files
    public static int Start(string cmdline, string dir, string inFile, string outFile, string errFile) {
        STARTUPINFO si = new STARTUPINFO();
        si.cb = Marshal.SizeOf(si);
        si.dwFlags = 0x100 | 0x1; // STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW
        si.wShowWindow = 0;       // SW_HIDE
        si.hStdInput = Open(inFile, false); si.hStdOutput = Open(outFile, true); si.hStdError = Open(errFile, true);
        PROCESS_INFORMATION pi;
        bool ok = CreateProcessW(null, new StringBuilder(cmdline), IntPtr.Zero, IntPtr.Zero, true, 0x10 /* CREATE_NEW_CONSOLE */,
                                 IntPtr.Zero, dir, ref si, out pi);
        int err = Marshal.GetLastWin32Error();
        CloseHandle(si.hStdInput); CloseHandle(si.hStdOutput); CloseHandle(si.hStdError);
        if (!ok) throw new Exception("CreateProcess failed (" + err + "): " + cmdline);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        return pi.dwProcessId;
    }
    // Ctrl-C handled again in this process and the ones it starts: a process started in a new process group
    // (as ctest starts a test) ignores Ctrl-C, and its children inherit that, so they would never see the key
    public static void AllowCtrlC() { SetConsoleCtrlHandler(IntPtr.Zero, false); }
    // a Ctrl-C (times of them, 300 ms apart) to every process on the console of process pid (this process
    // ignores them)
    public static bool CtrlC(int pid, int times) {
        FreeConsole();
        if (!AttachConsole(pid)) return false;
        SetConsoleCtrlHandler(IntPtr.Zero, true);
        bool r = true;
        for (int i = 0; i < times && r; i++) {
            if (i > 0) System.Threading.Thread.Sleep(300);
            r = GenerateConsoleCtrlEvent(0, 0);
        }
        FreeConsole();
        return r;
    }
}
"@
if ($SendCtrlC) { if ([NmzConsole]::CtrlC($SendCtrlC, $Times)) { exit 0 } else { exit 1 } } # the helper's own run

if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { Write-Output "usage: ctrl_c_windows.ps1 -Exe NEUROMZ.EXE [-Server NEUROMZ-SERVER.EXE]"; exit 2 }
[NmzConsole]::AllowCtrlC()
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$T = Join-Path ([IO.Path]::GetTempPath()) ("nmz_ctrlc." + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $T | Out-Null
$utf8 = New-Object Text.UTF8Encoding($false)
[IO.File]::WriteAllText("$T\client.conf", "", $utf8)
$env:NEUROMZ_CLIENT_CONFIG = "$T\client.conf" # never the user's own
$env:APPDATA = "$T\appdata"; $env:LOCALAPPDATA = "$T\localappdata"; $env:USERPROFILE = "$T"; $env:NO_COLOR = '1'
$script:fails = 0; $script:count = 0
$helper = $PSCommandPath

function Format-Arg([string]$a) { if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a } }
function Start-Nmz([string]$Path, [string[]]$Arguments, [string]$Name, [string]$In = 'NUL') {
    $cmd = (Format-Arg $Path) + ' ' + (($Arguments | ForEach-Object { Format-Arg $_ }) -join ' ')
    $id = [NmzConsole]::Start($cmd, $T, $In, "$T\$Name.out", "$T\$Name.err")
    $p = [Diagnostics.Process]::GetProcessById($id)
    [void]$p.Handle # kept open: the exit code stays readable after it ends
    return $p
}
function Read-Text([string]$Name) {
    $s = ''
    foreach ($f in "$T\$Name.out", "$T\$Name.err") {
        if (Test-Path $f) {
            $fs = [IO.File]::Open($f, 'Open', 'Read', 'ReadWrite')
            try { $s += (New-Object IO.StreamReader($fs, $utf8)).ReadToEnd() } finally { $fs.Close() }
        }
    }
    return $s
}
function Wait-Text([string]$Name, [string]$Pattern, [int]$Seconds) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $Seconds) {
        if ((Read-Text $Name) -match $Pattern) { return $true }
        Start-Sleep -Milliseconds 100
    }
    return $false
}
function Send-CtrlC([Diagnostics.Process]$p, [int]$Times = 1) {
    $h = Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $helper, '-SendCtrlC', $p.Id, '-Times', $Times) -WindowStyle Hidden -PassThru -Wait
    return $h.ExitCode -eq 0
}
function Test-That([bool]$ok, [string]$what, [string]$detail = '') {
    $script:count++
    if ($ok) { Write-Output "ok   $what" } else { $script:fails++; Write-Output "FAIL $what"; if ($detail) { Write-Output $detail } }
}
function Invoke-Nmz([string[]]$Arguments) { # a plain run, its output (errors included)
    $ErrorActionPreference = 'Continue' # PowerShell 5.1 turns a native program's error lines into errors
    $o = & $Exe @Arguments 2>&1 | ForEach-Object { "$_" } | Out-String
    return $o
}

try {
    # data: 4 inputs, 1 target
    $sb = New-Object Text.StringBuilder
    [void]$sb.Append("a,b,c,d,y`n")
    for ($i = 0; $i -lt 60000; $i++) {
        $a = ($i * 37 % 1000) / 1000; $b = ($i * 61 % 1000) / 1000; $c = ($i * 17 % 1000) / 1000; $d = ($i * 7 % 1000) / 1000
        [void]$sb.Append(("{0},{1},{2},{3},{4}`n" -f $a, $b, $c, $d, (2 * $a + $b)))
    }
    [IO.File]::WriteAllText("$T\data.csv", $sb.ToString(), $utf8)
    $o = Invoke-Nmz @('new', '4', '16:tanh', '1', '--seed', '1', '-o', "$T\m.nmz")
    Test-That ($o -match 'Saved') 'a model to work on' $o
    $o = Invoke-Nmz @('-m', "$T\m.nmz", 'train', "$T\data.csv", '--header', '--epochs', '1', '--device', 'cpu', '-o', "$T\m.nmz")
    Test-That ($o -match 'Trained 1 epoch') 'trained one epoch' $o

    # 1. importance (2.2: a group at a time): Ctrl-C keeps the groups finished by then, each with all its repeats;
    # before the first group has finished there is nothing to keep (exit 1). 100 small groups of 50 repeats each,
    # about 20 s on a CI runner (10 repeats took 4 s there and ended before the Ctrl-C)
    $g100 = (1..100 | ForEach-Object { 'g{0}={1}' -f $_, (($_ - 1) % 4) }) -join ';'
    $p = Start-Nmz $Exe @('-m', "$T\m.nmz", '--device', 'cpu', 'show', 'importance', '--data', "$T\data.csv", '--header', '--groups', $g100, '--repeats', '50') 'imp'
    $started = Wait-Text 'imp' 'importance: about' 60
    Start-Sleep -Milliseconds 3000
    $sent = Send-CtrlC $p
    $ended = $p.WaitForExit(60000)
    $text = Read-Text 'imp'
    Test-That ($started -and $sent -and $ended) 'importance: started, Ctrl-C sent, ended' $text
    if ($ended) {
        Test-That ($p.ExitCode -eq 0) "importance: exit 0 after Ctrl-C (got $($p.ExitCode))" $text
        Test-That ($text -match 'Stopped \(Ctrl-C\) after [1-9][0-9]* of 100 group\(s\), each with all its repeats') 'importance: says how many groups it kept' $text
        Test-That ($text -match '(?m)^Input importance on .*data\.csv: 60000 samples') 'importance: the ranking of those groups' $text
    } else { $p.Kill() }
    $p = Start-Nmz $Exe @('-m', "$T\m.nmz", '--device', 'cpu', 'show', 'importance', '--data', "$T\data.csv", '--header', '--repeats', '1000') 'imp0'
    $started = Wait-Text 'imp0' 'importance: about' 60
    Start-Sleep -Milliseconds 1500
    $sent = Send-CtrlC $p
    $ended = $p.WaitForExit(60000)
    $text = Read-Text 'imp0'
    Test-That ($started -and $sent -and $ended -and $p.ExitCode -eq 1 -and $text -match 'stopped before a whole group') 'importance: Ctrl-C before a whole group: exit 1, said' $text
    if (-not $ended) { $p.Kill() }

    # 2. training on this computer: Ctrl-C stops after the batch running and saves the model as it is to -o FILE
    $before = (Get-FileHash -LiteralPath "$T\m.nmz").Hash
    $env:NEUROMZ_TIMING = '1' # "training starts" (on the errors, unbuffered): the Ctrl-C handler is in place
    $p = Start-Nmz $Exe @('-m', "$T\m.nmz", 'train', "$T\data.csv", '--header', '--epochs', '100000', '--device', 'cpu', '-o', "$T\m2.nmz") 'train'
    $started = Wait-Text 'train' 'training starts' 60
    Start-Sleep -Milliseconds 1500
    $sent = Send-CtrlC $p
    $ended = $p.WaitForExit(30000)
    $text = Read-Text 'train'
    Test-That ($started -and $sent -and $ended) 'train: started, Ctrl-C sent, the program ended' $text
    if ($ended) {
        Test-That ($p.ExitCode -eq 0) "train: exit 0 after Ctrl-C (got $($p.ExitCode))" $text
        Test-That ($text -match '(?m)^Stopped \(Ctrl-C\) after batch [0-9]+ of [0-9]+ in epoch [0-9]+: the model as it is saved to .*m2\.nmz') 'train: one line says where it stopped and where the model went' $text
    } else { $p.Kill() }
    Test-That ((Test-Path -LiteralPath "$T\m2.nmz") -and (Get-FileHash -LiteralPath "$T\m2.nmz").Hash -ne $before) 'train: the model as it is was saved to -o FILE'
    Test-That ((Get-FileHash -LiteralPath "$T\m.nmz").Hash -eq $before) 'train: the model it was given is unchanged'
    $o = Invoke-Nmz @('-m', "$T\m2.nmz", 'show', 'params')
    Test-That ($LASTEXITCODE -eq 0) 'train: the saved model loads' $o

    # 3. Ctrl-C twice, 300 ms apart, during one long batch (a wide net, the whole set one batch, some seconds):
    #    the second ends the program
    $o = Invoke-Nmz @('new', '4', '1024:tanh', '1024:tanh', '1024:tanh', '1', '--seed', '1', '-o', "$T\wide.nmz")
    Test-That ($o -match 'Saved') 'a wide model' $o
    $p = Start-Nmz $Exe @('-m', "$T\wide.nmz", 'train', "$T\data.csv", '--header', '--epochs', '1000', '--batch', '60000', '--device', 'cpu', '-o', "$T\m3.nmz") 'train2'
    $started = Wait-Text 'train2' 'training starts' 60
    $sent = Send-CtrlC $p 2
    $ended = $p.WaitForExit(30000)
    $text = Read-Text 'train2'
    Test-That ($started -and $sent -and $ended) 'train, twice: started, two Ctrl-C sent, the program ended' $text
    if ($ended) {
        Test-That ($p.ExitCode -eq -1073741510) ("train, twice: ended by the second Ctrl-C (exit 0x{0:X8})" -f $p.ExitCode) $text
        Test-That ($text -notmatch 'Stopped \(Ctrl-C\)') 'train, twice: it did not wait for the batch' $text
    } else { $p.Kill() }
    Test-That (-not (Test-Path -LiteralPath "$T\m3.nmz")) 'train, twice: nothing saved'

    # 4. the shell: Ctrl-C stops the training, the model stays in the session, the next command saves it
    #    (paths relative to the folder the program runs in, $T)
    [IO.File]::WriteAllText("$T\shell.txt", "load m.nmz`ntrain data.csv --header --epochs 100000 --device cpu`nsave m4.nmz`n", $utf8)
    $p = Start-Nmz $Exe @() 'shell' "$T\shell.txt"
    $started = Wait-Text 'shell' 'training starts' 60
    Start-Sleep -Milliseconds 1500
    $sent = Send-CtrlC $p
    $ended = $p.WaitForExit(30000)
    $text = Read-Text 'shell'
    Remove-Item Env:\NEUROMZ_TIMING
    Test-That ($started -and $sent -and $ended) 'shell: started, Ctrl-C sent, the shell ended' $text
    if ($ended) {
        Test-That ($p.ExitCode -eq 0) "shell: exit 0 (got $($p.ExitCode))" $text
        Test-That ($text -match '(?m)^Stopped \(Ctrl-C\) after batch [0-9]+ of [0-9]+ in epoch [0-9]+: the model as it is, in this session') 'shell: one line says where it stopped and that the model is kept' $text
        Test-That ($text -match '(?m)^Saved .*m4\.nmz') 'shell: the next command ran (save)' $text
    } else { $p.Kill() }
    Test-That ((Test-Path -LiteralPath "$T\m4.nmz") -and (Get-FileHash -LiteralPath "$T\m4.nmz").Hash -ne $before) 'shell: the model as it is was saved'

    # 5. jobs wait on a server's training job: Ctrl-C detaches, the job goes on
    if ($Server) {
        $Server = (Resolve-Path -LiteralPath $Server).Path
        $S = "$T\srv"
        New-Item -ItemType Directory "$S", "$S\models", "$S\datasets", "$S\jobs" | Out-Null
        $tok = -join ((1..24) | ForEach-Object { '{0:x2}' -f (Get-Random -Maximum 256) })
        [IO.File]::WriteAllText("$S\tokens.conf", "cc read,train $tok`n", $utf8)
        $sp = Start-Nmz $Server @('--port', '0', '--port-file', "$S\port", '--models-dir', "$S\models", '--datasets-dir', "$S\datasets",
            '--tokens-file', "$S\tokens.conf", '--log-file', "$S\server.log", '--set', 'network.bind=127.0.0.1',
            '--set', "auth.accounts_file=$S\accounts.json", '--set', "jobs.dir=$S\jobs", '--set', "logging.audit_file=$S\audit.log",
            '--set', "storage.cache_dir=$S\cache") 'server'
        $sw = [Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 30 -and -not ((Test-Path "$S\port") -and (Get-Item "$S\port").Length -gt 0)) { Start-Sleep -Milliseconds 100 }
        $port = if (Test-Path "$S\port") { ([IO.File]::ReadAllText("$S\port")).Trim() } else { '' }
        Test-That ($port -ne '') 'server: started' (Read-Text 'server')
        if ($port) {
            [IO.File]::WriteAllText("$T\client.conf", "[srv]`nhost = 127.0.0.1`nport = $port`ntoken = $tok`n", $utf8)
            $o = Invoke-Nmz @('--profile', 'srv', 'new', '4', '16:tanh', '1', '--name', 'cc')
            Test-That ($o -match 'Network: ') 'server: a model' $o
            $o = Invoke-Nmz @('--profile', 'srv', '-m', 'cc', 'train', "$T\data.csv", '--header', '--epochs', '5000', '--patience', '100000', '--detach')
            $job = if ($o -match '(?m)^Job (j[0-9]+)') { $Matches[1] } else { '' }
            Test-That ($job -ne '') 'server: a training job' $o
            if ($job) {
                $p = Start-Nmz $Exe @('--profile', 'srv', 'jobs', 'wait', $job) 'wait'
                Start-Sleep -Milliseconds 3000
                $sent = Send-CtrlC $p
                $ended = $p.WaitForExit(30000)
                $text = Read-Text 'wait'
                Test-That ($sent -and $ended) 'jobs wait: Ctrl-C sent, it returned' $text
                if ($ended) {
                    Test-That ($p.ExitCode -eq 130) "jobs wait: exit 130 (got $($p.ExitCode))" $text
                    Test-That ($text -match "detached: job $job goes on") 'jobs wait: detached, the job goes on' $text
                    Test-That ($text -match "``jobs wait $job`` follows it again") 'jobs wait: says how to follow it again' $text
                } else { $p.Kill() }
                $o = Invoke-Nmz @('--profile', 'srv', 'jobs', 'show', $job)
                Test-That ($o -match 'running|queued|preparing') 'jobs wait: the job still runs' $o
                [void](Invoke-Nmz @('--profile', 'srv', 'jobs', 'cancel', $job))
                [void](Invoke-Nmz @('--profile', 'srv', 'jobs', 'wait', $job))
            }
        }
        [void](Send-CtrlC $sp) # the server stops cleanly on Ctrl-C
        if (-not $sp.WaitForExit(30000)) { $sp.Kill(); Test-That $false 'server: stopped on Ctrl-C' } else { Test-That $true 'server: stopped on Ctrl-C' }
    } else {
        Write-Output '     (no -Server: the jobs wait check is skipped)'
    }
} finally {
    Remove-Item -LiteralPath $T -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Output "ctrl_c_windows: $script:count checks, $script:fails failed"
if ($script:fails) { exit 1 }
exit 0
