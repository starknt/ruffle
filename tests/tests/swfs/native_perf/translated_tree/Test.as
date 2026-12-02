package {
    import flash.display.Sprite;
    import flash.events.Event;
    import flash.geom.Point;

    [SWF(width="1280", height="720", frameRate="60", backgroundColor="#ffffff")]
    public class Test extends Sprite {
        private var frame:int = 0;

        public function Test() {
            // Match static_tree and dirty_1_percent: 50 groups of 40 identical rectangles.
            var group:Sprite;
            for (var i:int = 0; i < 2000; i++) {
                if (i % 40 == 0) {
                    group = new Sprite();
                    addChild(group);
                }
                var box:Sprite = new Sprite();
                box.graphics.beginFill(0x48a0dd, 0.7);
                box.graphics.drawRect(0, 0, 12, 12);
                box.graphics.endFill();
                box.x = 4 + (i % 80) * 15;
                box.y = 4 + (int(i / 80) % 44) * 15;
                group.addChild(box);
            }
            addEventListener(Event.ENTER_FRAME, advance);
        }

        private function advance(event:Event):void {
            frame++;
            x = frame & 1;
            if (frame <= 2) {
                trace(getChildAt(0).localToGlobal(new Point()).x);
            }
        }
    }
}
