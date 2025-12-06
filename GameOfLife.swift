import Cocoa
import Metal
import MetalKit

let metalShaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void gameOfLifeStep(
    texture2d<float, access::read> inTexture [[texture(0)]],
    texture2d<float, access::write> outTexture [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int width = inTexture.get_width();
    int height = inTexture.get_height();
    
    if (gid.x >= width || gid.y >= height) return;
    
    // count living neighbors
    int neighbors = 0;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            if (dx == 0 && dy == 0) continue;
            
            int nx = int(gid.x) + dx;
            int ny = int(gid.y) + dy;
            
            // wrap around edges
            nx = (nx + width) % width;
            ny = (ny + height) % height;
            
            float4 cell = inTexture.read(uint2(nx, ny));
            if (cell.r > 0.5) neighbors++;
        }
    }
    
    float4 current = inTexture.read(gid);
    bool alive = current.r > 0.5;
    bool newState = (alive && (neighbors == 2 || neighbors == 3)) || (!alive && neighbors == 3);
    
    float4 color = newState ? float4(1.0, 1.0, 1.0, 1.0) : float4(0.0, 0.0, 0.0, 1.0);
    outTexture.write(color, gid);
}
"""

class GameOfLifeEngine
{
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let pipelineState: MTLComputePipelineState
    let width: Int
    let height: Int
    
    var currentTexture: MTLTexture
    var nextTexture: MTLTexture
    
    init(device: MTLDevice, width: Int, height: Int) throws
    {
        self.device = device
        self.width = width
        self.height = height
        
        guard let queue = device.makeCommandQueue() else
        {
            throw NSError(domain: "MetalError", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to create command queue"])
        }
        self.commandQueue = queue
        
        // compile shader
        let library = try device.makeLibrary(source: metalShaderSource, options: nil)
        guard let function = library.makeFunction(name: "gameOfLifeStep") else
        {
            throw NSError(domain: "MetalError", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to find kernel function"])
        }
        
        self.pipelineState = try device.makeComputePipelineState(function: function)
        
        // create textures
        let textureDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        textureDescriptor.usage = [.shaderRead, .shaderWrite]
        
        guard let tex1 = device.makeTexture(descriptor: textureDescriptor),
              let tex2 = device.makeTexture(descriptor: textureDescriptor) else {
            throw NSError(domain: "MetalError", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to create textures"])
        }
        
        self.currentTexture = tex1
        self.nextTexture = tex2
    }
    
    func randomize()
    {
        var pixels = [Float](repeating: 0, count: width * height * 4)
        for i in stride(from: 0, to: pixels.count, by: 4)
        {
            let alive = Float.random(in: 0...1) > 0.7
            pixels[i] = alive ? 1.0 : 0.0
            pixels[i+1] = alive ? 1.0 : 0.0
            pixels[i+2] = alive ? 1.0 : 0.0
            pixels[i+3] = 1.0
        }
        
        let region = MTLRegionMake2D(0, 0, width, height)
        currentTexture.replace(region: region, mipmapLevel: 0, withBytes: pixels, bytesPerRow: width * 4 * MemoryLayout<Float>.size)
    }
    
    func step()
    {
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return
        }
        
        encoder.setComputePipelineState(pipelineState)
        encoder.setTexture(currentTexture, index: 0)
        encoder.setTexture(nextTexture, index: 1)
        
        let threadGroupSize = MTLSize(width: 16, height: 16, depth: 1)
        let threadGroups = MTLSize(
            width: (width + threadGroupSize.width - 1) / threadGroupSize.width,
            height: (height + threadGroupSize.height - 1) / threadGroupSize.height,
            depth: 1
        )
        
        encoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        
        swap(&currentTexture, &nextTexture)
    }
    
    func getPixels() -> [Float]
    {
        var pixels = [Float](repeating: 0, count: width * height * 4)
        let region = MTLRegionMake2D(0, 0, width, height)
        currentTexture.getBytes(&pixels, bytesPerRow: width * 4 * MemoryLayout<Float>.size, from: region, mipmapLevel: 0)
        return pixels
    }
}

class SequentialGameOfLife
{
    var grid: [[Bool]]
    let width: Int
    let height: Int
    
    init(width: Int, height: Int)
    {
        self.width = width
        self.height = height
        self.grid = Array(repeating: Array(repeating: false, count: width), count: height)
    }
    
    func randomize()
    {
        for y in 0..<height
        {
            for x in 0..<width
            {
                grid[y][x] = Float.random(in: 0...1) > 0.7
            }
        }
    }
    
    func step()
    {
        var newGrid = grid
        
        for y in 0..<height
        {
            for x in 0..<width
            {
                var neighbors = 0
                
                for dy in -1...1
                {
                    for dx in -1...1
                    {
                        if dx == 0 && dy == 0 { continue }
                        
                        let nx = (x + dx + width) % width
                        let ny = (y + dy + height) % height
                        
                        if grid[ny][nx] { neighbors += 1 }
                    }
                }
                
                let alive = grid[y][x]
                newGrid[y][x] = (alive && (neighbors == 2 || neighbors == 3)) || (!alive && neighbors == 3)
            }
        }
        
        grid = newGrid
    }
}

class GameOfLifeView: NSView
{
    var pixels: [Float] = []
    var width: Int = 0
    var height: Int = 0
    
    override func draw(_ dirtyRect: NSRect)
    {
        super.draw(dirtyRect)
        
        guard !pixels.isEmpty else { return }
        
        let context = NSGraphicsContext.current?.cgContext
        let cellWidth = bounds.width / CGFloat(width)
        let cellHeight = bounds.height / CGFloat(height)
        
        for y in 0..<height
        {
            for x in 0..<width
            {
                let idx = (y * width + x) * 4
                let alive = pixels[idx] > 0.5
                
                context?.setFillColor(alive ? NSColor.white.cgColor : NSColor.black.cgColor)
                context?.fill(CGRect(x: CGFloat(x) * cellWidth, y: CGFloat(height - 1 - y) * cellHeight, width: cellWidth, height: cellHeight))
            }
        }
    }
    
    func updatePixels(_ newPixels: [Float], width: Int, height: Int)
    {
        self.pixels = newPixels
        self.width = width
        self.height = height
        needsDisplay = true
    }
}

class AppDelegate: NSObject, NSApplicationDelegate
{
    var window: NSWindow!
    var gameView: GameOfLifeView!
    var statusLabel: NSTextField!
    var metalEngine: GameOfLifeEngine?
    var cpuEngine: SequentialGameOfLife?
    var timer: Timer?
    
    let gridSize = 200
    var useMetal = true
    var generation = 0
    
    func applicationDidFinishLaunching(_ notification: Notification)
    {
        // create window
        window = NSWindow(
            contentRect: NSRect(x: 100, y: 100, width: 800, height: 850),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Conway's Game of Life - Metal vs CPU"
        window.center()
        
        let contentView = NSView(frame: NSRect(x: 0, y: 0, width: 800, height: 850))
        
        gameView = GameOfLifeView(frame: NSRect(x: 0, y: 50, width: 800, height: 800))
        gameView.wantsLayer = true
        gameView.layer?.backgroundColor = NSColor.black.cgColor
        contentView.addSubview(gameView)
        
        statusLabel = NSTextField(frame: NSRect(x: 10, y: 20, width: 600, height: 20))
        statusLabel.isBezeled = false
        statusLabel.isEditable = false
        statusLabel.backgroundColor = .clear
        contentView.addSubview(statusLabel)
        
        let toggleButton = NSButton(frame: NSRect(x: 620, y: 15, width: 170, height: 30))
        toggleButton.title = "Switch to CPU"
        toggleButton.bezelStyle = .rounded
        toggleButton.target = self
        toggleButton.action = #selector(toggleMode)
        contentView.addSubview(toggleButton)
        
        window.contentView = contentView
        window.makeKeyAndOrderFront(nil)
        
        setupEngines()
        
        timer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            self?.update()
        }
    }
    
    func setupEngines()
    {
        guard let device = MTLCreateSystemDefaultDevice() else
        {
            print("Metal is not supported on this device")
            return
        }
        
        do
        {
            metalEngine = try GameOfLifeEngine(device: device, width: gridSize, height: gridSize)
            metalEngine?.randomize()
            
            cpuEngine = SequentialGameOfLife(width: gridSize, height: gridSize)
            cpuEngine?.randomize()
            
            generation = 0
        }

        catch
        {
            print("Failed to initialize: \(error)")
        }
    }
    
    func update()
    {
        let startTime = CFAbsoluteTimeGetCurrent()
        
        if useMetal
        {
            metalEngine?.step()
            if let pixels = metalEngine?.getPixels()
            {
                gameView.updatePixels(pixels, width: gridSize, height: gridSize)
            }
        }
        else
        {
            cpuEngine?.step()
            var pixels = [Float](repeating: 0, count: gridSize * gridSize * 4)
            if let grid = cpuEngine?.grid
            {
                for y in 0..<gridSize
                {
                    for x in 0..<gridSize
                    {
                        let idx = (y * gridSize + x) * 4
                        let val: Float = grid[y][x] ? 1.0 : 0.0
                        pixels[idx] = val
                        pixels[idx+1] = val
                        pixels[idx+2] = val
                        pixels[idx+3] = 1.0
                    }
                }
            }
            gameView.updatePixels(pixels, width: gridSize, height: gridSize)
        }
        
        let elapsed = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
        generation += 1
        
        let mode = useMetal ? "Metal (GPU)" : "Sequential CPU"
        statusLabel.stringValue = String(format: "Mode: %@ | Generation: %d | Time: %.2f ms | FPS: %.1f", 
                                        mode, generation, elapsed, 1000.0 / elapsed)
    }
    
    @objc func toggleMode() 
    {
        useMetal.toggle()
        generation = 0
        
        if let button = window.contentView?.subviews.last as? NSButton 
        {
            button.title = useMetal ? "Switch to CPU" : "Switch to Metal"
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()

