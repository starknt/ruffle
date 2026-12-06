package {
    import flash.display.Loader;
    import flash.display.MovieClip;
    import flash.events.Event;
    import flash.net.URLRequest;
    import flash.utils.Dictionary;

    public class Test extends MovieClip {
        private const modes:Array = ["none", "stage", "timer", "both", "unload", "held"];
        private var seen:Dictionary = new Dictionary(true);
        private var savedLoaders:Array = [];
        private var held:Object;
        private var index:int = 0;
        private var frame:int = 0;
        private var parentCalls:int = 0;

        public function Test() {
            stage.addEventListener("parentProbe", parentListener);
            addEventListener(Event.ENTER_FRAME, step);
            loadNext();
        }
        private function parentListener(e:Event):void { ++parentCalls; }
        private function loadNext():void {
            var loader:Loader = new Loader();
            addChild(loader);
            savedLoaders.push(loader);
            loader.contentLoaderInfo.addEventListener(Event.COMPLETE, loaded);
            loader.load(new URLRequest("child.swf"));
        }
        private function loaded(e:Event):void {
            var loader:Loader = savedLoaders[index];
            var mode:String = modes[index++];
            var child:Object = loader.content;
            seen[child] = mode;
            if (mode == "held") held = child;
            child.arm(stage, mode);
            if (mode == "unload") loader.unload();
            else loader.unloadAndStop(false);
            trace(mode, "detached", loader.content == null,
                  "listener", stage.hasEventListener("probe-" + mode),
                  "timer", child.clock != null && child.clock.running);
            if (index < modes.length) loadNext();
        }
        private function survivors():String {
            var result:Array = [];
            for each (var label:String in seen) result.push(label);
            return result.sort().join(",");
        }
        private function step(e:Event):void {
            if (++frame == 42) {
                stage.dispatchEvent(new Event("parentProbe"));
                trace("survived", survivors(), "parent callbacks", parentCalls);
                for (var child:* in seen) child.cleanup(stage);
                held = null;
            }
            if (frame == 57) trace("survived manual cleanup", survivors().length);
        }
    }
}
