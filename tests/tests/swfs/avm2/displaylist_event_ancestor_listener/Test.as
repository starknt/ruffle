package {
    import flash.display.Sprite;
    import flash.events.Event;

    public class Test extends Sprite {
        private var container:Sprite = new Sprite();
        private var child:Sprite = new Sprite();
        private var first:Event;

        public function Test() {
            if (stage) {
                run();
            } else {
                addEventListener(Event.ADDED_TO_STAGE, run);
            }
        }

        private function run(start:Event = null):void {
            removeEventListener(Event.ADDED_TO_STAGE, run);
            addChild(container);
            trace("before unobserved edits");
            for (var i:int = 0; i < 4; i++) {
                container.addChild(child);
                container.removeChild(child);
            }
            trace("after unobserved edits");
            container.addEventListener(Event.ADDED_TO_STAGE, capture, true);
            container.addChild(child);
            container.removeChild(child);
            container.addEventListener(Event.ADDED_TO_STAGE, captureAgain, true);
            container.addChild(child);
        }

        private function capture(e:Event):void {
            trace("capture", e.eventPhase, e.bubbles, e.target === child);
            first = e;
            container.removeEventListener(Event.ADDED_TO_STAGE, capture, true);
            child.addEventListener(Event.ADDED_TO_STAGE, atTarget);
        }

        private function atTarget(e:Event):void {
            trace("target", e.eventPhase, e === first);
            child.removeEventListener(Event.ADDED_TO_STAGE, atTarget);
        }

        private function captureAgain(e:Event):void {
            trace("next", e.eventPhase, e !== first, child.hasEventListener(e.type));
        }
    }
}
