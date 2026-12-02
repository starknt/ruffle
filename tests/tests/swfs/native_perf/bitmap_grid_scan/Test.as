package {
    import flash.display.*;
    import flash.events.Event;

    [SWF(width="960", height="560", frameRate="60")]
    public class Test extends Sprite {
        private var canvas:BitmapData = new BitmapData(960, 560, false, 0);
        private var source:Shape = new Shape();
        private var result:Shape = new Shape();
        private var frame:uint = 0;
        public function Test() {
            addChild(new Bitmap(canvas));
            addChild(result);
            addEventListener(Event.ENTER_FRAME, step);
        }
        private function step(e:Event):void {
            var base:uint = 0x123400 + (++frame % 127);
            source.graphics.clear();
            for (var q:int = 0; q < 4; q++) {
                source.graphics.beginFill(base ^ (q * 0x303030));
                source.graphics.drawRect((q % 2) * 480, int(q / 2) * 280, 480, 280);
                source.graphics.endFill();
            }
            canvas.draw(source);
            var ok:Boolean = true;
            for (var x:int = 4; x < 960; x += 8) {
                for (var y:int = 4; y < 560; y += 8) {
                    q = (x < 480 ? 0 : 1) + (y < 280 ? 0 : 2);
                    if (canvas.getPixel32(x, y) != uint(0xff000000 | (base ^ (q * 0x303030)))) ok = false;
                }
            }
            if (!ok) trace("Unexpected pixel in grid scan at frame " + frame);
            result.graphics.clear();
            result.graphics.beginFill(ok ? 0x00ff00 : 0xff0000);
            result.graphics.drawRect(0, 0, 8, 8);
            result.graphics.endFill();
        }
    }
}
