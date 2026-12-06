package {
    import flash.display.MovieClip;
    import flash.events.Event;
    import flash.utils.Dictionary;

    public class Test extends MovieClip {
        private var retained:Effect;
        private var receivers:Dictionary = new Dictionary(true);
        private var frame:int;

        public function Test() {
            addEventListener(Event.ENTER_FRAME, step);
        }

        private function attach(kind:String, weak:Boolean):Effect {
            var clip:Effect = new Effect();
            addChild(clip);
            clip.stop();
            stage.addEventListener(kind, clip.hear, false, 0, weak);
            receivers[clip] = kind;
            removeChild(clip);
            return clip;
        }

        private function listen():void {
            for (var i:int = 0; i < 32; ++i) {
                attach("weak", true);
            }
            var weakFirst:Effect = attach("weakFirst", true);
            stage.addEventListener("weakFirst", weakFirst.hear);
            var strongFirst:Effect = attach("strongFirst", false);
            stage.addEventListener("strongFirst", strongFirst.hear, false, 0, true);
            var removed:Effect = attach("removed", false);
            stage.removeEventListener("removed", removed.hear);
            retained = attach("held", true);
            Effect.calls = 0;
            stage.dispatchEvent(new Event("weak"));
            trace("detached callbacks before GC", Effect.calls);
        }

        private function step(event:Event):void {
            ++frame;
            if (frame == 1) {
                listen();
            } else if (frame == 7 || frame == 12) {
                var names:Array = [];
                for each (var name:String in receivers) names.push(name);
                trace("retained receivers", names.sort().join(","));
                trace("stage weak", stage.hasEventListener("weak"), willTrigger("weak"));
                trace("stage held", stage.hasEventListener("held"), willTrigger("held"));
                Effect.calls = 0;
                for each (name in ["weak", "weakFirst", "strongFirst", "held", "removed"]) {
                    stage.dispatchEvent(new Event(name));
                }
                trace("callbacks after GC", Effect.calls);
                retained = null;
            }
        }
    }
}

import flash.display.MovieClip;
import flash.events.Event;

class Effect extends MovieClip {
    public static var calls:int;

    public function hear(event:Event):void {
        ++calls;
    }
}
