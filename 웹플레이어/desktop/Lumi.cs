using System;
using System.IO;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using System.ComponentModel;
using System.Text;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Web.WebView2.Core;

static class Program {
    public static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    public static string FileAt(string file) { return Path.Combine(Root, file); }
    public static string State(string file) { return FileAt(@"data\launcher\" + file); }
    [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr handle);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr handle, int cmd);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr handle);

    [STAThread]
    static void Main() {
        SetProcessDPIAware();
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        AppDomain.CurrentDomain.AssemblyResolve += (sender,args) => {
            string name = new AssemblyName(args.Name).Name;
            if (name != "Microsoft.Web.WebView2.WinForms" && name != "Microsoft.Web.WebView2.Core") return null;
            // Only resolve the SDK assemblies compiled into this launcher.
            using(var stream = typeof(Program).Assembly.GetManifestResourceStream(name+".dll")) {
                if (stream == null) return null;
                using (var reader = new BinaryReader(stream))
                    return Assembly.Load(reader.ReadBytes(checked((int)stream.Length)));
            }
        };
        try {
            foreach (string required in new [] { @"runtime\web\python.exe", @"runtime\mcp\python.exe",
                 @"runtime\engine\python.exe", @"runtime\ffmpeg\bin\ffmpeg.exe", @"runtime\ffmpeg\bin\ffprobe.exe",
                 @"runtime\serve.py", @"resources\apps\web_player\web\index.html", @"models\b2_video.py",
                 @"models\DL\pattern_regnet.pt" }) {
                if (!File.Exists(FileAt(required))) throw new Exception("압축 파일을 모두 풀어 주세요.\n필요한 파일을 찾지 못했습니다.\n"+required);
            }
            Directory.CreateDirectory(State(""));
            string key;
            using(var hash = System.Security.Cryptography.SHA256.Create()) {
                key = BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(Root.ToUpperInvariant())));
            }
            bool first;
            using (var guard = new Mutex(true,@"Local\LUMI-"+key,out first)) {
                if (!first) {
                    foreach(Process p in Process.GetProcessesByName("LUMI")) {
                        try {
                            if(p.Id == Process.GetCurrentProcess().Id || !String.Equals(p.MainModule.FileName,Application.ExecutablePath,StringComparison.OrdinalIgnoreCase)) continue;
                            if(IsIconic(p.MainWindowHandle)) ShowWindow(p.MainWindowHandle,9);
                            SetForegroundWindow(p.MainWindowHandle);
                        } catch { }
                    }
                    return;
                }
                string lockFile=State("instance.lock");
                using(var lease = File.Open(lockFile,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None)) {
                    Application.Run(new Player());
                }
            }
        } catch(Exception ex) {
            MessageBox.Show("루미를 시작하지 못했습니다.\n"+ex.Message+"\n\n쓰기 가능한 짧은 경로에 압축을 풀어 주세요.", "LUMI",MessageBoxButtons.OK,MessageBoxIcon.Warning);
        }
    }
}

// Kill only the processes owned by this launcher, even if the launcher crashes.
sealed class ProcessGroup : IDisposable {
    [DllImport("kernel32.dll",SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr security,string name);
    [DllImport("kernel32.dll",SetLastError=true)] static extern bool SetInformationJobObject(IntPtr job,int info,IntPtr data,int length);
    [DllImport("kernel32.dll",SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr obj);
    IntPtr handle;
    public ProcessGroup() {
        handle=CreateJobObject(IntPtr.Zero,null);
        if (handle==IntPtr.Zero) throw new Win32Exception();
        // JOBOBJECT_EXTENDED_LIMIT_INFORMATION for x64, BasicLimitInformation.LimitFlags
        int bytes=144;
        var buffer=Marshal.AllocHGlobal(bytes);
        try {
            Marshal.Copy(new byte[bytes],0,buffer,bytes);
            Marshal.WriteInt32(buffer,16,0x2000);
            if (!SetInformationJobObject(handle,9,buffer,bytes)) throw new Win32Exception();
        } finally { Marshal.FreeHGlobal(buffer); }
    }
    public void Add(Process p) {
        if(!AssignProcessToJobObject(handle,p.Handle)) { p.Kill(); throw new Win32Exception(); }
    }
    public void Dispose() { if(handle!=IntPtr.Zero) { CloseHandle(handle); handle=IntPtr.Zero; } }
}

sealed class Player : Form {
    readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval=180 };
    readonly Label message = new Label { Text="플레이어를 준비하고 있어요", Dock=DockStyle.Bottom, TextAlign=ContentAlignment.MiddleCenter, Height=58, ForeColor=Color.FromArgb(75,78,84) };
    readonly ProcessGroup group = new ProcessGroup();
    readonly Stopwatch watch = Stopwatch.StartNew();
    Process service;
    Control view;
    Action<string> navigate;
    bool opened, closing, browser;
    string url;
    bool sharingWindow;
    Size captureBounds;
    FormWindowState previousState;
    Rectangle previousBounds;

    void UpdateCaptureRegion() {
        if (!sharingWindow) {
            if (!captureBounds.IsEmpty) Region=null;
            captureBounds=Size.Empty;
            return;
        }
        if (WindowState==FormWindowState.Minimized || Width<1 || Height<1 || captureBounds==Size) return;
        // Chromium may suspend a captured window fully covered by a rectangular window.
        // Keep the entire player opaque. An off-window region makes the occlusion
        // test conservative without cutting a hole or changing any visible pixel.
        captureBounds=Size;
        var shape=new Region(new Rectangle(Point.Empty,Size));
        shape.Union(new Rectangle(-3,-3,1,1));
        Region=shape;
    }

    protected override void OnSizeChanged(EventArgs e) {
        base.OnSizeChanged(e);
        if (sharingWindow) UpdateCaptureRegion();
    }

    public Player() {
        Text="LUMI";
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor=Color.White;
        Font=new Font("Malgun Gothic",10);
        StartPosition=FormStartPosition.CenterScreen;
        FormBorderStyle=FormBorderStyle.FixedSingle;
        MaximizeBox=false;
        ClientSize=new Size(416,252);
        Padding=new Padding(30,39,30,23);
        var logo=new PictureBox { Dock=DockStyle.Fill, SizeMode=PictureBoxSizeMode.Zoom };
        logo.Image=Image.FromFile(Program.FileAt(@"resources\apps\web_player\web\logo-light.png"));
        Controls.Add(logo); Controls.Add(message);
        timer.Tick+=Poll;
        Shown+=Start;
    }

    async void Start(object sender,EventArgs e) {
        try {
            foreach(string name in new[]{"port","stop","error","device","display","go"}) File.Delete(Program.State(name));
            var start = new ProcessStartInfo(Program.FileAt(@"runtime\web\python.exe"),@"-I -B -X utf8 -u runtime\serve.py") {
                CreateNoWindow=true, UseShellExecute=false, WorkingDirectory=Program.Root
            };
            service=Process.Start(start);
            group.Add(service);
            File.WriteAllText(Program.State("go"),"1");
            timer.Start();
        } catch(Exception ex) { Fail("서버를 시작하지 못했습니다.\n"+ex.Message); return; }
        try {
            var setup = PrepareView();
            if (await Task.WhenAny(setup,Task.Delay(30000)) != setup)
                throw new TimeoutException("WebView2 시작 시간이 초과됐습니다.");
            await setup;
        } catch(Exception ex) {
            if (closing) return;
            try { File.WriteAllText(Program.State("view.log"),ex.ToString()); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            if (view!=null) { view.Dispose(); view=null; }
            navigate=null;
        } finally { browser=true; }
    }

    // Keep WebView2 types out of the server and timer paths. Even a binding
    // failure during JIT compilation can then fall back to the default browser.
    async Task PrepareView() {
        CoreWebView2Environment.SetLoaderDllFolderPath(Program.FileAt(@"runtime\ui"));
        var env=await CoreWebView2Environment.CreateAsync(null,Program.FileAt(@"data\browser"));
        if (closing || browser) return;
        var view=new WebView2 { Visible=false, Dock=DockStyle.Fill };
        this.view=view;
        Controls.Add(view);
        await view.EnsureCoreWebView2Async(env);
        if (closing || browser) return;
        view.CoreWebView2.WebMessageReceived+=(s,args)=>{
            if (closing || url==null || !args.Source.StartsWith(url,StringComparison.Ordinal)) return;
            if (args.WebMessageAsJson=="\"lumi.capture.start\"") sharingWindow=true;
            else if (args.WebMessageAsJson=="\"lumi.capture.end\"") sharingWindow=false;
            else return;
            UpdateCaptureRegion();
        };
        view.CoreWebView2.NavigationStarting+=(s,args)=>{
            Uri dest;
            if (url!=null && Uri.TryCreate(args.Uri,UriKind.Absolute,out dest) && (dest.Scheme=="http" || dest.Scheme=="https") &&
                !args.Uri.StartsWith(url,StringComparison.OrdinalIgnoreCase)) {
                args.Cancel=true;
                Process.Start(new ProcessStartInfo(args.Uri){UseShellExecute=true});
            }
        };
        view.CoreWebView2.ContainsFullScreenElementChanged+=(s,args)=>{
            bool full=view.CoreWebView2.ContainsFullScreenElement;
            if (full) {
                previousState=WindowState;
                previousBounds=WindowState==FormWindowState.Normal ? Bounds : RestoreBounds;
                var screen=Screen.FromControl(this);
                WindowState=FormWindowState.Normal;
                FormBorderStyle=FormBorderStyle.None;
                Bounds=screen.Bounds;
            } else {
                FormBorderStyle=FormBorderStyle.Sizable;
                if (!previousBounds.IsEmpty) Bounds=previousBounds;
                WindowState=previousState;
            }
            UpdateCaptureRegion();
        };
        view.CoreWebView2.NavigationCompleted+=(s,args)=>{
            if (closing || view.Visible) return;
            if(!args.IsSuccess) { External(); return; }
            message.Visible=false;
            Padding=Padding.Empty;
            FormBorderStyle=FormBorderStyle.Sizable;
            MaximizeBox=true;
            var a=Screen.FromControl(this).WorkingArea;
            Size=new Size(Math.Min(1440,(int)(a.Width*.92)),Math.Min(920,(int)(a.Height*.92)));
            MinimumSize=new Size(Math.Min(740,a.Width),Math.Min(500,a.Height));
            CenterToScreen();
            view.Visible=true; view.BringToFront(); view.Focus();
            File.WriteAllText(Program.State("display"),"window");
        };
        navigate=view.CoreWebView2.Navigate;
    }
    void External() {
        if(view!=null) view.Visible=false;
        message.Visible=true;
        try {
            Process.Start(new ProcessStartInfo(url){UseShellExecute=true});
            message.Text="브라우저에서 열었습니다.\n이 창을 닫으면 루미가 종료됩니다.";
        } catch { message.Text="브라우저에서 열어 주세요.\n"+url; }
        File.WriteAllText(Program.State("display"),"browser");
    }
    void Poll(object sender,EventArgs e) {
        if(closing) return;
        try {
            if(service.HasExited) {
                Fail(File.Exists(Program.State("error")) ? File.ReadAllText(Program.State("error")) : "서버가 중단됐습니다. data\\launcher 폴더의 로그를 확인해 주세요.");
                return;
            }
            if(opened) return;
            if(watch.Elapsed.TotalSeconds>195) { Fail("서버 시작 시간이 초과됐습니다. 압축 해제 상태를 확인해 주세요."); return; }
            if(watch.Elapsed.TotalSeconds>5) message.Text="영상 분석 서버에 연결하고 있어요";
            if(!File.Exists(Program.State("port")) || !browser) return;
            int port;
            if(!int.TryParse(File.ReadAllText(Program.State("port")),out port) || port<8765 || port>8864) return;
            url="http://127.0.0.1:"+port+"/";
            opened=true;
            if(navigate==null) { External(); return; }
            try { navigate(url); }
            catch (InvalidOperationException) { External(); }
            catch (COMException) { External(); }
        } catch (IOException) { }
        catch(Exception ex) { Fail("루미를 열 수 없습니다.\n"+ex.Message); }
    }
    void Fail(string why) {
        timer.Stop();
        MessageBox.Show(this,why,"LUMI",MessageBoxButtons.OK,MessageBoxIcon.Warning);
        Close();
    }
    protected override void OnFormClosing(FormClosingEventArgs e) {
        closing=true;
        timer.Stop();
        try {
            if(service!=null && !service.HasExited) {
                File.WriteAllText(Program.State("stop"),"1");
                service.WaitForExit(1200);
            }
        } catch { }
        group.Dispose();
        if(view!=null) view.Dispose();
        foreach(string name in new[]{"port","go","stop","display"}) try { File.Delete(Program.State(name)); } catch { }
        base.OnFormClosing(e);
    }
}
