using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class Launcher
{
    const string Url = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz";
    const string Digest = "b5bd28026facbca690b9bd546d98e638a1fa9351298de0896f0d31073c4e7a81";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Desktop = Path.Combine(Root, "desktop", "MeetingBro.exe");

    [STAThread]
    static int Main()
    {
        Application.EnableVisualStyles();
        try
        {
            using (File.Open(Path.Combine(Root, ".launcher.lock"), FileMode.OpenOrCreate,
                             FileAccess.ReadWrite, FileShare.None))
            {
                if (!Ready() && !Setup())
                    return 1;
                Process.Start(StartInfo(Desktop, "")).Dispose();
            }
            return 0;
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message + "\n\nIf setup is already running, wait for it to finish. " +
                "Otherwise check that the folder is writable and launch MeetingBro again.",
                "MeetingBro", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    static bool Ready()
    {
        return File.Exists(Desktop) && File.Exists(Path.Combine(Root, "desktop", "READY"));
    }

    static bool Setup()
    {
        using (var form = new Form {
            Text = "MeetingBro setup", ClientSize = new Size(520, 160),
            StartPosition = FormStartPosition.CenterScreen, FormBorderStyle = FormBorderStyle.FixedDialog,
            MaximizeBox = false, MinimizeBox = false
        })
        {
            var message = new Label {
                Left = 18, Top = 18, Width = 480, Height = 84,
                Text = "First use requires an internet connection to download Python and " +
                    "MeetingBro components (about 1.1 GB). Allow 4 GB of free disk space.\n\n" +
                    "After setup you can start MeetingBro offline."
            };
            var download = new Button { Left = 298, Top = 112, Width = 95, Text = "Download" };
            var cancel = new Button { Left = 403, Top = 112, Width = 95, Text = "Cancel",
                                      DialogResult = DialogResult.Cancel };
            form.CancelButton = cancel;
            form.Controls.AddRange(new Control[] { message, download, cancel });
            bool running = false;
            form.FormClosing += (s, e) => e.Cancel = running;
            Exception failure = null;
            download.Click += async (s, e) => {
                running = true;
                download.Enabled = cancel.Enabled = false;
                var log = new TextBox { Multiline = true, ReadOnly = true,
                    ScrollBars = ScrollBars.Vertical, Dock = DockStyle.Fill };
                form.Controls.Add(log);
                log.BringToFront();
                try
                {
                    await Task.Run(() => Install(line => log.Invoke(
                        new Action(() => log.AppendText(line + Environment.NewLine)))));
                }
                catch (Exception ex) { failure = ex; }
                running = false;
                form.DialogResult = DialogResult.OK;
            };
            if (form.ShowDialog() != DialogResult.OK)
                return false;
            if (failure != null)
                throw failure;
            return true;
        }
    }

    static void Install(Action<string> report)
    {
        if (!File.Exists(Path.Combine(Root, "payload", "bootstrap.py")))
            throw new FileNotFoundException("Missing payload/bootstrap.py. Extract the full package.");
        if (!File.Exists(Path.Combine(Environment.SystemDirectory, "msvcp140.dll")))
            throw new InvalidOperationException("Microsoft Visual C++ x64 runtime is missing. " +
                "See README.txt for the Microsoft download page.");
        string runtime = "runtime-" + Guid.NewGuid().ToString("N");
        string directory = Path.Combine(Root, runtime);
        Directory.CreateDirectory(directory);
        string archive = Path.Combine(directory, "python.tar.gz");
        try
        {
            report("Downloading Python...");
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            using (var client = new WebClient())
                client.DownloadFile(Url, archive);
            report("Verifying Python...");
            using (var sha = SHA256.Create())
            using (var stream = File.OpenRead(archive))
            {
                var hash = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "");
                if (!Digest.Equals(hash, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Python download failed SHA-256 verification.");
            }
            report("Extracting Python...");
            Run(Path.Combine(Environment.SystemDirectory, "tar.exe"),
                "-xzf " + runtime + @"\python.tar.gz -C " + runtime, report);
            File.Delete(archive);
            Run(Path.Combine(directory, "python", "python.exe"),
                @"-I -B -X utf8 payload\bootstrap.py", report);
            if (!Ready())
                throw new InvalidDataException("Setup did not finish creating the desktop app.");
        }
        catch
        {
            // Only discard this attempt, never a runtime published by bootstrap.
            if (!Ready())
            {
                try { Directory.Delete(directory, true); }
                catch (IOException) { report("Could not remove " + runtime); }
                catch (UnauthorizedAccessException) { report("Could not remove " + runtime); }
            }
            throw;
        }
    }

    static ProcessStartInfo StartInfo(string file, string arguments)
    {
        return new ProcessStartInfo(file, arguments) { WorkingDirectory = Root, UseShellExecute = false };
    }

    static void Run(string file, string arguments, Action<string> report)
    {
        var info = StartInfo(file, arguments);
        info.CreateNoWindow = true;
        info.RedirectStandardOutput = info.RedirectStandardError = true;
        info.StandardOutputEncoding = info.StandardErrorEncoding = Encoding.UTF8;
        using (var process = new Process { StartInfo = info })
        {
            string error = null;
            process.ErrorDataReceived += (s, e) => {
                if (!String.IsNullOrWhiteSpace(e.Data))
                    error = e.Data;
            };
            process.Start();
            process.BeginErrorReadLine();
            string line;
            while ((line = process.StandardOutput.ReadLine()) != null)
                report(line);
            process.WaitForExit();
            if (process.ExitCode != 0)
                throw new InvalidOperationException(Path.GetFileName(file) + " exited with code " +
                    process.ExitCode + ".\n" + error);
        }
    }
}
