// NPU-SR 1-Click Windows GUI & Silent Installer (MIT License)
// Compiles with built-in Windows .NET Framework 4.x csc.exe (zero external SDKs).
// Embeds install.ps1 as a manifest resource and streams live installation progress.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("NPU-SR Setup")]
[assembly: AssemblyDescription("1-Click Windows Installer for NPU-SR (Qualcomm Hexagon NPU Super-Resolution)")]
[assembly: AssemblyProduct("NPU-SR")]
[assembly: AssemblyCompany("NPU-SR Contributors")]
[assembly: AssemblyVersion("4.0.1.0")]
[assembly: AssemblyFileVersion("4.0.1.0")]

namespace NpuSrSetup
{
    internal sealed class Options
    {
        public bool Help;
        public bool Silent;
        public bool Uninstall;
        public bool PurgeCache;
        public bool SkipFfmpeg;
        public bool SkipSetup;
        public bool SkipAppRuntime;
        public bool SkipPath;
        public bool SkipRegister;
        public string Version = "latest";
        public string InstallDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "npu-sr",
            "app"
        );
        public string WheelPath = "";
    }

    internal static class NativeScript
    {
        public static string ExtractEmbeddedInstallScript()
        {
            var asm = Assembly.GetExecutingAssembly();
            string resName = null;
            foreach (var name in asm.GetManifestResourceNames())
            {
                if (name.EndsWith("install.ps1", StringComparison.OrdinalIgnoreCase))
                {
                    resName = name;
                    break;
                }
            }
            if (resName == null)
            {
                throw new InvalidOperationException("Embedded install.ps1 resource is missing.");
            }
            string tempPath = Path.Combine(
                Path.GetTempPath(),
                "npu-sr-install-" + Guid.NewGuid().ToString("N") + ".ps1"
            );
            using (var stream = asm.GetManifestResourceStream(resName))
            using (var file = File.Create(tempPath))
            {
                stream.CopyTo(file);
            }
            return tempPath;
        }

        public static string QuoteArg(string value)
        {
            if (string.IsNullOrEmpty(value)) return "\"\"";
            return "\"" + value.Replace("\"", "\\\"") + "\"";
        }

        public static string BuildPowerShellArguments(string scriptPath, Options opts)
        {
            var parts = new List<string>
            {
                "-NoProfile",
                "-ExecutionPolicy", "Bypass",
                "-File", QuoteArg(scriptPath),
                "-InstallDir", QuoteArg(opts.InstallDir),
                "-Version", QuoteArg(opts.Version)
            };
            string selfExe = Assembly.GetExecutingAssembly().Location;
            if (!string.IsNullOrEmpty(selfExe) && File.Exists(selfExe))
            {
                parts.Add("-SetupExeSource");
                parts.Add(QuoteArg(selfExe));
            }
            if (!string.IsNullOrEmpty(opts.WheelPath))
            {
                parts.Add("-WheelPath");
                parts.Add(QuoteArg(opts.WheelPath));
            }
            if (opts.Uninstall) parts.Add("-Uninstall");
            if (opts.PurgeCache) parts.Add("-PurgeCache");
            if (opts.SkipFfmpeg) parts.Add("-SkipFfmpeg");
            if (opts.SkipSetup) parts.Add("-SkipSetup");
            if (opts.SkipAppRuntime) parts.Add("-SkipAppRuntime");
            if (opts.SkipPath) parts.Add("-SkipPath");
            if (opts.SkipRegister) parts.Add("-SkipRegister");
            return string.Join(" ", parts);
        }

        public static int Run(Options opts, Action<string> onLine)
        {
            string scriptPath = ExtractEmbeddedInstallScript();
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    Arguments = BuildPowerShellArguments(scriptPath, opts),
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };
                // Clear inherited PSModulePath (e.g. from PowerShell 7 / pwsh) so
                // Windows PowerShell 5.1 always loads its own built-in modules cleanly.
                psi.EnvironmentVariables.Remove("PSModulePath");
                using (var proc = new Process { StartInfo = psi })
                {
                    proc.OutputDataReceived += (s, e) => { if (e.Data != null && onLine != null) onLine(e.Data); };
                    proc.ErrorDataReceived += (s, e) => { if (e.Data != null && onLine != null) onLine(e.Data); };
                    proc.Start();
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
            }
            finally
            {
                try { if (File.Exists(scriptPath)) File.Delete(scriptPath); } catch { }
            }
        }
    }

    internal sealed class SetupForm : Form
    {
        private readonly Options _opts;
        private readonly TextBox _dirBox;
        private readonly CheckBox _cbFfmpeg;
        private readonly CheckBox _cbSetup;
        private readonly CheckBox _cbPath;
        private readonly Button _btnInstall;
        private readonly Button _btnUninstall;
        private readonly Button _btnClose;
        private readonly ProgressBar _progress;
        private readonly RichTextBox _log;
        private readonly Label _statusLabel;
        private bool _running;

        public SetupForm(Options opts)
        {
            _opts = opts;
            Text = "NPU-SR Setup — Qualcomm Hexagon NPU Super-Resolution";
            ClientSize = new Size(720, 520);
            MinimumSize = new Size(640, 460);
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(24, 26, 31);
            ForeColor = Color.FromArgb(236, 240, 244);
            Font = new Font("Segoe UI", 9.5f);

            string arch = Program.GetNativeArch().ToUpperInvariant();

            var title = new Label
            {
                Text = "NPU-SR Installer",
                Font = new Font("Segoe UI Semibold", 17f),
                ForeColor = Color.White,
                Location = new Point(22, 16),
                AutoSize = true
            };
            var subtitle = new Label
            {
                Text = "1-click isolated installation (no Python or Git required)  |  Detected: Windows " + arch,
                ForeColor = Color.FromArgb(160, 174, 192),
                Location = new Point(24, 52),
                AutoSize = true
            };

            var dirLabel = new Label
            {
                Text = "Install location:",
                Location = new Point(24, 88),
                AutoSize = true
            };
            _dirBox = new TextBox
            {
                Text = _opts.InstallDir,
                Location = new Point(132, 84),
                Width = 480,
                BackColor = Color.FromArgb(35, 39, 46),
                ForeColor = Color.White,
                BorderStyle = BorderStyle.FixedSingle,
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right
            };
            var btnBrowse = new Button
            {
                Text = "Browse...",
                Location = new Point(620, 82),
                Size = new Size(76, 26),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(48, 54, 64),
                ForeColor = Color.White,
                Anchor = AnchorStyles.Top | AnchorStyles.Right
            };
            btnBrowse.FlatAppearance.BorderColor = Color.FromArgb(72, 80, 94);
            btnBrowse.Click += (s, e) =>
            {
                using (var dlg = new FolderBrowserDialog { SelectedPath = _dirBox.Text })
                {
                    if (dlg.ShowDialog(this) == DialogResult.OK) _dirBox.Text = dlg.SelectedPath;
                }
            };

            _cbFfmpeg = new CheckBox
            {
                Text = "Download pinned native FFmpeg (recommended for video upscaling)",
                Checked = !_opts.SkipFfmpeg,
                Location = new Point(24, 120),
                AutoSize = true
            };
            _cbSetup = new CheckBox
            {
                Text = "Acquire starter models & prove Hexagon NPU / hardware codecs (npu-sr setup)",
                Checked = !_opts.SkipSetup,
                Location = new Point(24, 146),
                AutoSize = true
            };
            _cbPath = new CheckBox
            {
                Text = "Add npu-sr.exe to User PATH (run 'npu-sr' from any terminal)",
                Checked = !_opts.SkipPath,
                Location = new Point(24, 172),
                AutoSize = true
            };

            _statusLabel = new Label
            {
                Text = _opts.Uninstall ? "Ready to uninstall NPU-SR." : "Ready to install NPU-SR.",
                ForeColor = Color.FromArgb(144, 205, 244),
                Location = new Point(24, 204),
                AutoSize = true
            };

            _progress = new ProgressBar
            {
                Location = new Point(24, 228),
                Size = new Size(672, 16),
                Style = ProgressBarStyle.Continuous,
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right
            };

            _log = new RichTextBox
            {
                Location = new Point(24, 254),
                Size = new Size(672, 204),
                ReadOnly = true,
                BackColor = Color.FromArgb(15, 17, 21),
                ForeColor = Color.FromArgb(214, 222, 235),
                Font = new Font("Consolas", 9f),
                BorderStyle = BorderStyle.FixedSingle,
                Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right
            };

            _btnInstall = new Button
            {
                Text = "Install / Update",
                Location = new Point(432, 472),
                Size = new Size(132, 34),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(37, 99, 235),
                ForeColor = Color.White,
                Font = new Font("Segoe UI Semibold", 9.5f),
                Anchor = AnchorStyles.Bottom | AnchorStyles.Right
            };
            _btnInstall.FlatAppearance.BorderSize = 0;
            _btnInstall.Click += (s, e) => StartAction(uninstall: false);

            _btnUninstall = new Button
            {
                Text = "Uninstall",
                Location = new Point(24, 472),
                Size = new Size(104, 34),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(62, 40, 44),
                ForeColor = Color.FromArgb(254, 202, 202),
                Anchor = AnchorStyles.Bottom | AnchorStyles.Left
            };
            _btnUninstall.FlatAppearance.BorderColor = Color.FromArgb(127, 29, 29);
            _btnUninstall.Click += (s, e) =>
            {
                var confirm = MessageBox.Show(
                    this,
                    "Remove NPU-SR from " + _dirBox.Text + " and clean your User PATH?\n(Cached models in %LOCALAPPDATA%\\npu-sr are kept.)",
                    "Uninstall NPU-SR",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question
                );
                if (confirm == DialogResult.Yes) StartAction(uninstall: true);
            };

            _btnClose = new Button
            {
                Text = "Close",
                Location = new Point(576, 472),
                Size = new Size(120, 34),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(48, 54, 64),
                ForeColor = Color.White,
                Anchor = AnchorStyles.Bottom | AnchorStyles.Right
            };
            _btnClose.FlatAppearance.BorderColor = Color.FromArgb(72, 80, 94);
            _btnClose.Click += (s, e) => Close();

            Controls.AddRange(new Control[]
            {
                title, subtitle, dirLabel, _dirBox, btnBrowse,
                _cbFfmpeg, _cbSetup, _cbPath, _statusLabel, _progress, _log,
                _btnUninstall, _btnInstall, _btnClose
            });

            if (_opts.Uninstall)
            {
                Shown += (s, e) => _btnUninstall.PerformClick();
            }
        }

        private void AppendLog(string line)
        {
            if (InvokeRequired)
            {
                BeginInvoke((Action)(() => AppendLog(line)));
                return;
            }
            _log.AppendText(line + Environment.NewLine);
            _log.SelectionStart = _log.TextLength;
            _log.ScrollToCaret();
            if (line.StartsWith("==> "))
            {
                _statusLabel.Text = line.Substring(4);
            }
        }

        private async void StartAction(bool uninstall)
        {
            if (_running) return;
            _running = true;
            _opts.InstallDir = _dirBox.Text.Trim();
            _opts.Uninstall = uninstall;
            _opts.SkipFfmpeg = !_cbFfmpeg.Checked;
            _opts.SkipSetup = !_cbSetup.Checked;
            _opts.SkipPath = !_cbPath.Checked;

            _btnInstall.Enabled = false;
            _btnUninstall.Enabled = false;
            _btnClose.Enabled = false;
            _log.Clear();
            _progress.Style = ProgressBarStyle.Marquee;
            _progress.MarqueeAnimationSpeed = 25;
            _statusLabel.ForeColor = Color.FromArgb(144, 205, 244);
            _statusLabel.Text = uninstall ? "Uninstalling NPU-SR..." : "Installing NPU-SR...";

            int code = -1;
            try
            {
                code = await Task.Run(() => NativeScript.Run(_opts, AppendLog));
            }
            catch (Exception ex)
            {
                AppendLog("[ERROR] " + ex.Message);
            }

            _progress.Style = ProgressBarStyle.Continuous;
            _progress.Value = code == 0 ? 100 : 0;
            _running = false;
            _btnInstall.Enabled = true;
            _btnUninstall.Enabled = true;
            _btnClose.Enabled = true;

            if (code == 0)
            {
                _statusLabel.ForeColor = Color.FromArgb(134, 239, 172);
                _statusLabel.Text = uninstall
                    ? "Uninstall complete."
                    : "Installation complete! Open a new Terminal and run: npu-sr doctor";
            }
            else
            {
                _statusLabel.ForeColor = Color.FromArgb(252, 165, 165);
                _statusLabel.Text = "Operation failed (exit code " + code + "). Check the log below.";
            }
        }
    }

    internal static class Program
    {
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool IsWow64Process2(IntPtr hProcess, out ushort pProcessMachine, out ushort pNativeMachine);

        [DllImport("kernel32.dll")]
        private static extern bool AttachConsole(int dwProcessId);
        private const int ATTACH_PARENT_PROCESS = -1;

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        internal static string GetNativeArch()
        {
            try
            {
                ushort procM, natM;
                if (IsWow64Process2(Process.GetCurrentProcess().Handle, out procM, out natM))
                {
                    if (natM == 0xAA64) return "arm64";
                    if (natM == 0x8664) return "x64";
                }
            }
            catch { }
            try
            {
                using (var key = Microsoft.Win32.Registry.LocalMachine.OpenSubKey(
                    @"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"))
                {
                    var val = key != null ? key.GetValue("PROCESSOR_ARCHITECTURE") as string : null;
                    if (!string.IsNullOrEmpty(val) && val.IndexOf("ARM64", StringComparison.OrdinalIgnoreCase) >= 0)
                        return "arm64";
                }
            }
            catch { }
            string pa = Environment.GetEnvironmentVariable("PROCESSOR_ARCHITEW6432")
                ?? Environment.GetEnvironmentVariable("PROCESSOR_ARCHITECTURE")
                ?? "x64";
            return pa.IndexOf("ARM64", StringComparison.OrdinalIgnoreCase) >= 0 ? "arm64" : "x64";
        }

        private static Options ParseArgs(string[] args)
        {
            var opts = new Options();
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                string low = a.ToLowerInvariant();
                if (low == "-h" || low == "--help" || low == "/?") opts.Help = true;
                else if (low == "/s" || low == "--silent" || low == "-s") opts.Silent = true;
                else if (low == "--uninstall" || low == "/uninstall") opts.Uninstall = true;
                else if (low == "--purge-cache") opts.PurgeCache = true;
                else if (low == "--no-ffmpeg") opts.SkipFfmpeg = true;
                else if (low == "--no-setup") opts.SkipSetup = true;
                else if (low == "--no-app-runtime") opts.SkipAppRuntime = true;
                else if (low == "--no-path") opts.SkipPath = true;
                else if (low == "--no-register") opts.SkipRegister = true;
                else if ((low == "--version" || low == "-v") && i + 1 < args.Length) opts.Version = args[++i];
                else if ((low == "--install-dir" || low == "-d") && i + 1 < args.Length) opts.InstallDir = args[++i];
                else if (low == "--wheel" && i + 1 < args.Length) opts.WheelPath = args[++i];
            }
            return opts;
        }

        private static void PrintHelp()
        {
            Console.WriteLine("NPU-SR Windows Setup (no Python or Git required)");
            Console.WriteLine("Usage: npu-sr-setup.exe [options]");
            Console.WriteLine("  /S, --silent          Run silently without GUI");
            Console.WriteLine("  --install-dir <path>  Install location (default: %LOCALAPPDATA%\\npu-sr\\app)");
            Console.WriteLine("  --version <tag>       Release tag to install (default: latest)");
            Console.WriteLine("  --wheel <path>        Install from a local npu_sr-*.whl file");
            Console.WriteLine("  --no-ffmpeg           Skip pinned FFmpeg download during setup");
            Console.WriteLine("  --no-setup            Skip initial npu-sr setup / model probe");
            Console.WriteLine("  --no-app-runtime      Skip Windows App Runtime 2.x check");
            Console.WriteLine("  --no-path             Do not modify User PATH");
            Console.WriteLine("  --no-register         Do not write Windows Installed Apps registry key");
            Console.WriteLine("  --uninstall           Uninstall NPU-SR");
            Console.WriteLine("  --purge-cache         Also delete %LOCALAPPDATA%\\npu-sr model/QNN cache on uninstall");
        }

        [STAThread]
        private static int Main(string[] args)
        {
            var opts = ParseArgs(args);
            if (opts.Help)
            {
                if (!Console.IsOutputRedirected) AttachConsole(ATTACH_PARENT_PROCESS);
                PrintHelp();
                Console.Out.Flush();
                return 0;
            }
            if (opts.Silent)
            {
                if (!Console.IsOutputRedirected) AttachConsole(ATTACH_PARENT_PROCESS);
                try
                {
                    int exitCode = NativeScript.Run(opts, line => Console.WriteLine(line));
                    Console.Out.Flush();
                    return exitCode;
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine("NPU-SR Setup error: " + ex.Message);
                    Console.Error.Flush();
                    return 1;
                }
            }

            try { SetProcessDPIAware(); } catch { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupForm(opts));
            return 0;
        }
    }
}
