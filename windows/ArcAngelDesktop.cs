using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Windows.Forms;

static class Program
{
    private const string BaseUrl = "http://127.0.0.1:8082/";

    [STAThread]
    static int Main(string[] args)
    {
        string mode = args.Length > 0 ? args[0].Trim().ToLowerInvariant() : "open";
        string dir = AppDomain.CurrentDomain.BaseDirectory;

        if (mode == "run")
        {
            string script = Path.Combine(dir, "Start-ArcAngel.ps1");
            return RunHiddenPowerShell(script, "", null);
        }

        if (mode == "stop")
        {
            string script = Path.Combine(dir, "Stop-ArcAngel.ps1");
            StringBuilder err = new StringBuilder();
            int code = RunHiddenPowerShell(script, "", err);
            if (code != 0)
            {
                MessageBox.Show(
                    "停止 Qwen4 ArcAngel 失败：\n" + err.ToString().Trim(),
                    "Qwen4 ArcAngel",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
            }
            return code;
        }

        // Default: "open"
        if (IsArcAngelReady())
        {
            OpenBrowser(BaseUrl);
            return 0;
        }

        string openScript = Path.Combine(dir, "Open-ArcAngel.ps1");
        StringBuilder output = new StringBuilder();
        int rc = RunHiddenPowerShell(openScript, "-CheckOnly", output);
        if (rc == 0)
        {
            OpenBrowser(BaseUrl);
            return 0;
        }

        string msg = output.ToString().Trim();
        if (string.IsNullOrEmpty(msg))
            msg = "启动 Qwen4 ArcAngel 失败，请检查日志：" + Path.Combine(dir, "arcangel.log");
        MessageBox.Show(msg, "Qwen4 ArcAngel", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return rc;
    }

    static bool IsArcAngelReady()
    {
        try
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(BaseUrl + "health");
            req.Proxy = null;
            req.Timeout = 1500;
            req.ReadWriteTimeout = 1500;
            req.AllowAutoRedirect = false;
            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            using (StreamReader sr = new StreamReader(resp.GetResponseStream()))
            {
                string body = sr.ReadToEnd();
                return body.Contains("\"status\"") && body.Contains("\"ok\"") && body.Contains("arcangel");
            }
        }
        catch
        {
            return false;
        }
    }

    static int RunHiddenPowerShell(string scriptPath, string extraArgs, StringBuilder capture)
    {
        ProcessStartInfo psi = new ProcessStartInfo
        {
            FileName = @"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" + scriptPath + "\"" +
                        (string.IsNullOrEmpty(extraArgs) ? "" : " " + extraArgs),
            WorkingDirectory = Path.GetDirectoryName(scriptPath),
            UseShellExecute = false,
            CreateNoWindow = true,
            WindowStyle = ProcessWindowStyle.Hidden,
            RedirectStandardOutput = capture != null,
            RedirectStandardError = capture != null
        };

        using (Process p = Process.Start(psi))
        {
            if (capture != null)
            {
                string stdout = p.StandardOutput.ReadToEnd();
                string stderr = p.StandardError.ReadToEnd();
                p.WaitForExit();
                if (!string.IsNullOrWhiteSpace(stdout)) capture.AppendLine(stdout);
                if (!string.IsNullOrWhiteSpace(stderr)) capture.AppendLine(stderr);
            }
            else
            {
                p.WaitForExit();
            }
            return p.ExitCode;
        }
    }

    static void OpenBrowser(string url)
    {
        Process.Start(new ProcessStartInfo { FileName = url, UseShellExecute = true });
    }
}
